// Copyright The Kubeflow Authors.
// SPDX-License-Identifier: Apache-2.0

package controller

import (
	"context"
	"errors"
	"testing"
	"time"

	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	apiruntime "k8s.io/apimachinery/pkg/runtime"
	"k8s.io/client-go/tools/events"
	clocktesting "k8s.io/utils/clock/testing"
	"k8s.io/utils/ptr"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/client/interceptor"
	js "sigs.k8s.io/jobset/api/jobset/v1alpha2"
	ac "sigs.k8s.io/jobset/client-go/applyconfiguration/jobset/v1alpha2"

	trainer "github.com/kubeflow/trainer/v2/pkg/apis/trainer/v1alpha1"
	jobruntimes "github.com/kubeflow/trainer/v2/pkg/runtime"
	utiltesting "github.com/kubeflow/trainer/v2/pkg/util/testing"
)

type deadlineRuntime struct{ fakeRuntime }

// Keep the stored conditions. The real reconciler owns Suspended and DeadlineExceeded.
func (*deadlineRuntime) TrainJobStatus(context.Context, *trainer.TrainJob) (*trainer.TrainJobStatus, error) {
	return nil, nil
}

func TestResumeDeadline(t *testing.T) {
	for _, tc := range []struct {
		name          string
		suspend, deny bool
		limit         int64
	}{
		{"Rejected", false, true, 60},
		{"Accepted", false, false, 60},
		{"StillSuspended", true, false, 60},
		{"RejectedNoDeadline", false, true, 0},
		{"AcceptedAfter45s", false, true, 60},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			job := utiltesting.MakeTrainJobWrapper("default", "demo").RuntimeRef(trainer.SchemeGroupVersion.WithKind(trainer.TrainingRuntimeKind), "demo").Obj()
			job.Spec.ActiveDeadlineSeconds = tc.limit
			job.Spec.Suspend = ptr.To(tc.suspend)
			job.CreationTimestamp = metav1.NewTime(time.Now().Add(-time.Hour).Truncate(time.Second))
			job.Status.Conditions = []metav1.Condition{{Type: trainer.TrainJobSuspended, Status: metav1.ConditionTrue, Reason: "Suspended", LastTransitionTime: job.CreationTimestamp}}
			key := client.ObjectKeyFromObject(job)
			child := &js.JobSet{ObjectMeta: metav1.ObjectMeta{Name: key.Name, Namespace: key.Namespace}, Spec: js.JobSetSpec{Suspend: ptr.To(true)}}
			denied := errors.New("simulated JobSet resume rejection")
			calls := 0
			cli := utiltesting.NewClientBuilder().WithObjects(job, child).WithStatusSubresource(job).WithInterceptorFuncs(interceptor.Funcs{
				Apply: func(ctx context.Context, c client.WithWatch, obj apiruntime.ApplyConfiguration, _ ...client.ApplyOption) error {
					calls++
					desired := obj.(*ac.JobSetApplyConfiguration).Spec.Suspend
					if tc.deny && !*desired {
						return denied
					}
					current := &js.JobSet{}
					if err := c.Get(ctx, key, current); err != nil {
						return err
					}
					current.Spec.Suspend = desired
					return c.Update(ctx, current)
				},
			}).Build()
			fr := &deadlineRuntime{fakeRuntime{objsToApply: []apiruntime.ApplyConfiguration{ac.JobSet(key.Name, key.Namespace).WithSpec(ac.JobSetSpec().WithSuspend(tc.suspend))}}}
			clock := clocktesting.NewFakeClock(time.Now())
			r := &TrainJobReconciler{client: cli, clock: clock, recorder: events.NewFakeRecorder(10), runtimes: map[string]jobruntimes.Runtime{jobruntimes.RuntimeRefToRuntimeRegistryKey(job.Spec.RuntimeRef): fr}}
			// Kubernetes stamps the transition using wall time. Anchor subsequent fake times to the persisted value.
			var anchor time.Time
			for i, sec := range []int{0, 45, 59, 61} {
				if tc.name == "AcceptedAfter45s" && sec == 45 {
					tc.deny = false
				}
				if i > 0 {
					clock.SetTime(anchor.Add(time.Duration(sec) * time.Second))
				}
				result, err := r.Reconcile(ctx, ctrl.Request{NamespacedName: key})
				if (tc.deny && !errors.Is(err, denied)) || (!tc.deny && err != nil) || calls != i+1 {
					t.Fatalf("apply calls=%d error=%v", calls, err)
				}
				stored := &trainer.TrainJob{}
				if err := cli.Get(ctx, key, stored); err != nil {
					t.Fatal(err)
				}
				cond := meta.FindStatusCondition(stored.Status.Conditions, trainer.TrainJobSuspended)
				if cond == nil || (!tc.suspend && (cond.Reason != "Resumed" || cond.Status != metav1.ConditionFalse)) || (tc.suspend && cond.Status != metav1.ConditionTrue) {
					t.Fatalf("unexpected condition %+v", cond)
				}
				if i == 0 {
					anchor = cond.LastTransitionTime.Time
					if tc.suspend {
						anchor = clock.Now()
					}
				}
				failed := meta.FindStatusCondition(stored.Status.Conditions, trainer.TrainJobFailed)
				expired := sec > 60 && tc.limit > 0 && !tc.suspend
				state := "absent"
				current := &js.JobSet{}
				err = cli.Get(ctx, key, current)
				if expired {
					if failed == nil || failed.Status != metav1.ConditionTrue || failed.Reason != "DeadlineExceeded" || !apierrors.IsNotFound(err) {
						t.Fatalf("expected deadline and deletion, failed=%v get=%v", failed, err)
					}
				} else {
					if failed != nil || err != nil || current.Spec.Suspend == nil || *current.Spec.Suspend != (tc.deny || tc.suspend) {
						t.Fatalf("failed=%v get=%v suspend=%v", failed, err, current.Spec.Suspend)
					}
					state = "unsuspended"
					if *current.Spec.Suspend {
						state = "suspended"
					}
				}
				if (sec == 45 || sec == 59) && tc.limit > 0 && !tc.suspend && result.RequeueAfter != time.Duration(60-sec)*time.Second {
					t.Fatalf("remaining=%v", result.RequeueAfter)
				}
				reason := "-"
				if failed != nil {
					reason = failed.Reason
				}
				t.Logf("+%02ds  condition=%s  JobSet=%s  failure=%s", sec, cond.Reason, state, reason)
			}
		})
	}
}
