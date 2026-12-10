import pytest
import math
import numpy as np
import pandas as pd
import energy_system_control as esc
from energy_system_control.sim.state import SimulationState
from energy_system_control.core.base_classes import InitContext, EnvironmentalData


# ============================================================================
# GasGrid
# ============================================================================

class TestGasGrid:
    """Tests for GasGrid (grids/grids.py)."""

    def test_init_default(self):
        g = esc.GasGrid(name='gas')
        assert g.name == 'gas'

    def test_init_custom_utility_type(self):
        g = esc.GasGrid(name='gas', utility_type='fuel')
        assert g.name == 'gas'

    def test_set_inherited_port_values(self):
        """GasGrid port should get LHV=47000 and density=0.7."""
        g = esc.GasGrid(name='gas')
        g.create_ports()
        state = SimulationState()
        state.environmental_data = EnvironmentalData(temperature_cold_water=283.15)
        result = g.set_inherited_port_values(state)
        port_name = g.port_name
        assert port_name in result
        assert result[port_name]['LHV'] == 47000
        assert result[port_name]['density'] == 0.7
        assert g.ports[port_name].LHV == 47000