import pytest
import math
import numpy as np
import pandas as pd
import energy_system_control as esc
from energy_system_control.sim.state import SimulationState
from energy_system_control.core.base_classes import InitContext, EnvironmentalData



# ============================================================================
# EmergencyFlare
# ============================================================================

class TestEmergencyFlare:
    """Tests for EmergencyFlare (emergency_flare.py)."""

    def test_init(self):
        f = esc.EmergencyFlare(name='flare', max_biogas_consumption_kW=10.0)
        assert f.name == 'flare'
        assert f.max_biogas_consumption_kW == 10.0









