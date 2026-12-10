import pytest
import math
import numpy as np
import pandas as pd
import energy_system_control as esc
from energy_system_control.sim.state import SimulationState
from energy_system_control.core.base_classes import InitContext, EnvironmentalData


# ============================================================================
# InternalCombustionEngine
# ============================================================================

class TestInternalCombustionEngine:
    """Tests for InternalCombustionEngine (combustion_engine.py)."""

    def test_init(self):
        eng = esc.InternalCombustionEngine(name='engine', P_el_design=5.0, efficiency_el=0.35, fuel='biogas')
        assert eng.name == 'engine'
        assert eng.P_el_design == 5.0
        assert eng.electric_port_name == 'engine_electricity_port'
        assert eng.fuel_port_name == 'engine_biogas_port'