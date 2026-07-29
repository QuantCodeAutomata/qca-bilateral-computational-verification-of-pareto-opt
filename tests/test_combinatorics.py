"""
Tests for src/combinatorics.py: ordered partitions, d(A_n) recursion,
matrix construction, and structural validation.
"""

from __future__ import annotations

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.combinatorics import (
    ordered_set_partitions,
    count_ordered_partitions,
    d_A_recursion,
    enumerate_support_patterns,
    support_pattern_to_matrix,
    validate_support_pattern,
    enumerate_An,
    partition_to_str,
)


# ---------------------------------------------------------------------------
# Ordered set partitions
# ---------------------------------------------------------------------------

class TestOrderedSetPartitions:
    def test_single_element(self):
        """One element: only one ordered partition ({1},)."""
        result = ordered_set_partitions(frozenset({1}))
        assert len(result) == 1
        assert result[0] == (frozenset({1}),)

    def test_two_elements_count(self):
        """N={1,2}: ordered Bell number b(2) = 3."""
        result = ordered_set_partitions(frozenset({1, 2}))
        assert len(result) == 3

    def test_three_elements_count(self):
        """N={1,2,3}: ordered Bell number b(3) = 13."""
        result = ordered_set_partitions(frozenset({1, 2, 3}))
        assert len(result) == 13

    def test_four_elements_count(self):
        """N={1,2,3,4}: ordered Bell number b(4) = 75."""
        result = ordered_set_partitions(frozenset({1, 2, 3, 4}))
        assert len(result) == 75

    def test_no_duplicates(self):
        """All returned partitions are distinct."""
        result = ordered_set_partitions(frozenset({1, 2, 3}))
        seen = set()
        for p in result:
            key = tuple(frozenset(s) for s in p)
            assert key not in seen, f"Duplicate: {key}"
            seen.add(key)

    def test_each_partition_is_valid(self):
        """Every partition covers all agents exactly once."""
        agents = frozenset({1, 2, 3})
        result = ordered_set_partitions(agents)
        for partition in result:
            union = frozenset()
            seen = set()
            for stage in partition:
                assert len(stage) > 0
                assert len(stage & seen) == 0, "Stage overlaps with earlier stage."
                seen |= stage
                union |= stage
            assert union == agents

    def test_two_elements_explicit(self):
        """Check the three explicit partitions for {1, 2}."""
        result = ordered_set_partitions(frozenset({1, 2}))
        result_keys = {tuple(frozenset(s) for s in p) for p in result}
        expected = {
            (frozenset({1, 2}),),
            (frozenset({1}), frozenset({2})),
            (frozenset({2}), frozenset({1})),
        }
        assert result_keys == expected


# ---------------------------------------------------------------------------
# Ordered Bell numbers
# ---------------------------------------------------------------------------

class TestCountOrderedPartitions:
    def test_zero_elements(self):
        assert count_ordered_partitions(0) == 1

    def test_one_element(self):
        assert count_ordered_partitions(1) == 1

    def test_two_elements(self):
        assert count_ordered_partitions(2) == 3

    def test_three_elements(self):
        assert count_ordered_partitions(3) == 13

    def test_four_elements(self):
        assert count_ordered_partitions(4) == 75


# ---------------------------------------------------------------------------
# d(A_n) recursion
# ---------------------------------------------------------------------------

class TestDARecursion:
    def test_boundary_minus1(self):
        """d(A_{-1}) = 1 by definition."""
        assert d_A_recursion(-1) == 1

    def test_boundary_0(self):
        """d(A_0) = 1 by definition."""
        assert d_A_recursion(0) == 1

    def test_d_A1(self):
        """d(A_1) = 3."""
        assert d_A_recursion(1) == 3

    def test_d_A2(self):
        """d(A_2) = 13."""
        assert d_A_recursion(2) == 13

    def test_d_A3(self):
        """d(A_3) = 75."""
        assert d_A_recursion(3) == 75

    def test_matches_ordered_bell(self):
        """d(A_n) equals the ordered Bell number for n+1 agents."""
        for n in [1, 2, 3]:
            assert d_A_recursion(n) == count_ordered_partitions(n + 1)


# ---------------------------------------------------------------------------
# enumerate_An
# ---------------------------------------------------------------------------

class TestEnumerateAn:
    def test_n1_count(self):
        partitions = enumerate_An(1)
        assert len(partitions) == 3

    def test_n2_count(self):
        partitions = enumerate_An(2)
        assert len(partitions) == 13

    def test_n3_count(self):
        partitions = enumerate_An(3)
        assert len(partitions) == 75

    def test_agent_set_correct(self):
        """For n=2, all partitions should cover exactly {1,2,3}."""
        partitions = enumerate_An(2)
        expected_agents = frozenset({1, 2, 3})
        for p in partitions:
            union = frozenset().union(*p)
            assert union == expected_agents

    def test_no_duplicate_classes(self):
        """No two partitions should have the same support pattern."""
        partitions = enumerate_An(2)
        keys = set()
        for p in partitions:
            key = tuple(frozenset(s) for s in p)
            assert key not in keys
            keys.add(key)


# ---------------------------------------------------------------------------
# support_pattern_to_matrix
# ---------------------------------------------------------------------------

class TestSupportPatternToMatrix:
    def test_single_stage_all_agents(self):
        """All agents in one stage → identity-like column with equal weights."""
        agents = frozenset({1, 2})
        stages = [frozenset({1, 2})]
        Lambda = support_pattern_to_matrix(stages, agents)
        assert Lambda.shape == (2, 2)
        # First column: each agent gets weight 0.5
        np.testing.assert_allclose(Lambda[:, 0], [0.5, 0.5])
        # Second column: zero
        np.testing.assert_allclose(Lambda[:, 1], [0.0, 0.0])

    def test_sequential_stages(self):
        """Agent 1 alone in stage 1, agent 2 alone in stage 2."""
        agents = frozenset({1, 2})
        stages = [frozenset({1}), frozenset({2})]
        Lambda = support_pattern_to_matrix(stages, agents)
        assert Lambda.shape == (2, 2)
        np.testing.assert_allclose(Lambda[:, 0], [1.0, 0.0])
        np.testing.assert_allclose(Lambda[:, 1], [0.0, 1.0])

    def test_columns_are_simplex_vectors(self):
        """Each nonzero column should sum to 1 (simplex condition)."""
        agents = frozenset({1, 2, 3})
        stages = [frozenset({1, 3}), frozenset({2})]
        Lambda = support_pattern_to_matrix(stages, agents)
        for col in range(Lambda.shape[1]):
            col_sum = Lambda[:, col].sum()
            # Nonzero columns sum to 1; zero columns sum to 0
            assert col_sum in [0.0, 1.0] or abs(col_sum - 1.0) < 1e-10 or col_sum < 1e-10

    def test_zero_columns_on_right(self):
        """Zero columns must appear only to the right of nonzero columns."""
        agents = frozenset({1, 2, 3})
        for stages in enumerate_support_patterns(agents):
            Lambda = support_pattern_to_matrix(stages, agents)
            found_zero_col = False
            for col in range(Lambda.shape[1]):
                if Lambda[:, col].sum() < 1e-10:
                    found_zero_col = True
                elif found_zero_col:
                    pytest.fail(f"Nonzero column after zero column in {stages}")


# ---------------------------------------------------------------------------
# validate_support_pattern
# ---------------------------------------------------------------------------

class TestValidateSupportPattern:
    def test_valid_single_stage(self):
        assert validate_support_pattern([frozenset({1, 2})], frozenset({1, 2}))

    def test_valid_sequential(self):
        assert validate_support_pattern(
            [frozenset({1}), frozenset({2})], frozenset({1, 2})
        )

    def test_invalid_overlap(self):
        assert not validate_support_pattern(
            [frozenset({1, 2}), frozenset({1})], frozenset({1, 2})
        )

    def test_invalid_missing_agent(self):
        assert not validate_support_pattern(
            [frozenset({1})], frozenset({1, 2})
        )

    def test_invalid_empty_stage(self):
        assert not validate_support_pattern(
            [frozenset(), frozenset({1, 2})], frozenset({1, 2})
        )

    def test_empty_stages(self):
        assert not validate_support_pattern([], frozenset({1, 2}))


# ---------------------------------------------------------------------------
# partition_to_str
# ---------------------------------------------------------------------------

class TestPartitionToStr:
    def test_single_stage(self):
        p = (frozenset({1, 2}),)
        s = partition_to_str(p)
        assert "{1,2}" in s

    def test_two_stages(self):
        p = (frozenset({1}), frozenset({2}))
        s = partition_to_str(p)
        assert "{1}" in s and "{2}" in s
