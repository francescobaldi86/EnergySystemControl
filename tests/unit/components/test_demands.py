import pytest
import math
import numpy as np
import pandas as pd
import energy_system_control as esc
from energy_system_control.sim.state import SimulationState
from energy_system_control.core.base_classes import InitContext, EnvironmentalData


# ============================================================================
# ConstantPowerDemand
# ============================================================================

class TestConstantPowerDemand:
    """Tests for ConstantPowerDemand (demands.py)."""

    def test_init(self):
        d = esc.ConstantPowerDemand(name='demand', demand_type='electricity', power=-5.0)
        assert d.name == 'demand'
        assert d.power == -5.0
        assert d.demand_type == 'electricity'


# ============================================================================
# IEAHotWaterDemand (backwards-compat alias)
# ============================================================================

class TestIEAHotWaterDemand:
    """IEAHotWaterDemand should be equivalent to HotWaterDemand.from_iea."""

    def test_init(self):
        from energy_system_control.components.explicit_components.demands import IEAHotWaterDemand
        d = IEAHotWaterDemand(name='dhw', reference_temperature=40, profile_name='M')
        assert d.name == 'dhw'
        assert d.T_ref == 40 + 273.15