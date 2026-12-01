#! /usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import torch
from botorch.utils.feasible_volume import (
    estimate_feasible_volume,
    get_feasible_samples,
    get_outcome_feasibility_probability,
)
from botorch.utils.testing import BotorchTestCase, MockModel, MockPosterior


class TestFeasibleVolumeEstimates(BotorchTestCase):
    def test_feasible_samples(self):
        # -X[0]+X[1]>=1
        inequality_constraints = [(torch.tensor([0, 1]), torch.tensor([-1.0, 1.0]), 1)]
        box_samples = torch.tensor([[1.1, 2.0], [0.9, 2.1], [1.5, 2], [1.8, 2.2]])

        feasible_samples, p_linear = get_feasible_samples(
            samples=box_samples, inequality_constraints=inequality_constraints
        )

        feasible = box_samples[:, 1] - box_samples[:, 0] >= 1

        self.assertTrue(
            torch.all(torch.eq(feasible_samples, box_samples[feasible])).item()
        )
        self.assertEqual(p_linear, feasible.sum(0).float().item() / feasible.size(0))

    def test_outcome_feasibility_probability(self):
        for dtype in (torch.float, torch.double):
            samples = torch.zeros(1, 1, 1, device=self.device, dtype=dtype)
            mm = MockModel(MockPosterior(samples=samples))
            X = torch.zeros(1, 1, device=self.device, dtype=torch.double)

            for outcome_constraints in [
                [lambda y: y[..., 0] - 0.5],
                [lambda y: y[..., 0] + 1.0],
            ]:
                p_outcome = get_outcome_feasibility_probability(
                    model=mm,
                    X=X,
                    outcome_constraints=outcome_constraints,
                    nsample_outcome=2,
                )
                feasible = outcome_constraints[0](samples) <= 0
                self.assertEqual(p_outcome, feasible)

    def test_outcome_feasibility_probability_multidimensional_batch(self):
        # Share of locations whose posterior feasibility is at least the
        # threshold. The same points must give the same value in [0, 1]
        # for every batch shape, including multidimensional batches.
        constraint = [lambda y: y[..., 0] - 0.5]
        batch_shapes = ((6,), (2, 3), (3, 2), (1, 6), (2, 1, 3))
        cases = (
            ([0.0, 0.0, 0.0, 1.0, 1.0, 1.0], 0.5),
            ([0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 1.0),
            ([1.0, 1.0, 1.0, 1.0, 1.0, 1.0], 0.0),
        )
        for dtype in (torch.float, torch.double):
            for values, expected in cases:
                outcome = torch.tensor(values, device=self.device, dtype=dtype)
                for batch_shape in batch_shapes:
                    with self.subTest(
                        dtype=dtype, batch_shape=batch_shape, expected=expected
                    ):
                        samples = outcome.reshape(*batch_shape, 1, 1)
                        # Feature dim is 2, so a denominator of ``X.numel()``
                        # would not match the number of tested locations.
                        X = torch.zeros(
                            *batch_shape, 1, 2, device=self.device, dtype=dtype
                        )
                        p_outcome = get_outcome_feasibility_probability(
                            model=MockModel(MockPosterior(samples=samples)),
                            X=X,
                            outcome_constraints=constraint,
                            nsample_outcome=4,
                            threshold=0.1,
                            seed=0,
                        )
                        self.assertEqual(p_outcome, expected)
                        self.assertGreaterEqual(p_outcome, 0.0)
                        self.assertLessEqual(p_outcome, 1.0)

            # Constraint satisfied by every posterior sample, for the batch
            # shapes where counting only ``X.size(0)`` used to exceed 1.
            always_feasible = [lambda y: -torch.ones_like(y[..., 0])]
            for batch_shape in ((6,), (2, 3), (3, 2)):
                with self.subTest(dtype=dtype, batch_shape=batch_shape, feasible="all"):
                    samples = torch.zeros(
                        *batch_shape, 1, 1, device=self.device, dtype=dtype
                    )
                    X = torch.zeros(*batch_shape, 1, 1, device=self.device, dtype=dtype)
                    p_outcome = get_outcome_feasibility_probability(
                        model=MockModel(MockPosterior(samples=samples)),
                        X=X,
                        outcome_constraints=always_feasible,
                        nsample_outcome=8,
                        seed=1,
                    )
                    self.assertEqual(p_outcome, 1.0)

    def test_estimate_feasible_volume(self):
        for dtype in (torch.float, torch.double):
            for samples in (
                torch.zeros(1, 2, 1, device=self.device, dtype=dtype),
                torch.ones(1, 1, 1, device=self.device, dtype=dtype),
            ):
                mm = MockModel(MockPosterior(samples=samples))
                bounds = torch.ones((2, 1))
                outcome_constraints = [lambda y: y[..., 0] - 0.5]

                p_linear, p_outcome = estimate_feasible_volume(
                    bounds=bounds,
                    model=mm,
                    outcome_constraints=outcome_constraints,
                    nsample_feature=2,
                    nsample_outcome=1,
                    dtype=dtype,
                )

                self.assertEqual(p_linear, 1.0)
                self.assertEqual(p_outcome, 1.0 - samples[0, 0].item())

                p_linear, p_outcome = estimate_feasible_volume(
                    bounds=bounds,
                    model=mm,
                    outcome_constraints=None,
                    nsample_feature=2,
                    nsample_outcome=1,
                    dtype=dtype,
                )
                self.assertEqual(p_linear, 1.0)
                self.assertEqual(p_outcome, 1.0)
