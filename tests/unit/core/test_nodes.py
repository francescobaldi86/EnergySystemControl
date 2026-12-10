"""Tests for Node class (core/node.py)."""

import pytest
from energy_system_control.core.node import Node


def test_node_init():
    n = Node('mynode', ['electricity', 'heat'])
    assert n.name == 'mynode'
    assert n.layers == ['electricity', 'heat']


def test_node_reset_flow_data():
    n = Node('n', ['a', 'b', 'c'])
    # Mutate then reset
    n.flow['a'] = 10.0
    n.reset_flow_data()
    assert n.flow == {'a': 0.0, 'b': 0.0, 'c': 0.0}


def test_node_balance_not_implemented():
    n = Node('n', ['electricity'])
    with pytest.raises(NotImplementedError):
        n.balance({'electricity': 1.0})


def test_node_single_layer():
    n = Node('single', ['electricity'])
    assert n.flow == {'electricity': 0.0}
