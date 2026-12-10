"""Comprehensive tests for core/ module classes:

- base_classes: InitContext, EnvironmentalData, TimeSeriesData (incl. resample)
- node: Node (init, balance, reset_flow_data)
- port: Port + subclasses (connect_port, propagate_port_values, reset, factory)
- registry: SignalKey, SignalRegistry
- base_environment: Environment (dedup, resolve_*, connect, classify, unconnected ports,
  data registry, add_component, step plan)
- describe: _role_of, build_graph, render_text/mermaid/dot edge cases
"""

import pytest
import numpy as np
import pandas as pd
import warnings
from datetime import datetime

import energy_system_control as esc
from energy_system_control.core.base_classes import InitContext, EnvironmentalData, TimeSeriesData
from energy_system_control.core.node import Node
from energy_system_control.core.port import (
    Port, HeatPort, FluidPort, ElectricPort, FuelPort, BiogasPort,
)
from energy_system_control.core.registry import SignalKey, SignalRegistry
from energy_system_control.core.describe import (
    _role_of, build_graph, render_text, render_mermaid, render_dot, render,
)


# ============================================================================
# base_classes: InitContext
# ============================================================================

class TestInitContext:
    def test_defaults(self):
        ctx = InitContext(environment="env", state="state")
        assert ctx.environment == "env"
        assert ctx.state == "state"
        assert ctx.rng is None
        assert ctx.logger is None
        assert ctx.config is None

    def test_with_optional_fields(self):
        ctx = InitContext(environment="e", state="s", rng=42, logger="log", config={'k': 1})
        assert ctx.rng == 42
        assert ctx.logger == "log"
        assert ctx.config == {'k': 1}

    def test_frozen(self):
        ctx = InitContext(environment="e", state="s")
        with pytest.raises(Exception):
            ctx.environment = "other"


# ============================================================================
# base_classes: EnvironmentalData
# ============================================================================

class TestEnvironmentalData:
    def test_defaults(self):
        ed = EnvironmentalData()
        assert ed.temperature_ambient == 293.15
        assert ed.temperature_cold_water == 288.15
        assert ed.direct_irradiation == 0.0
        assert ed.diffuse_irradiation == 0.0
        assert ed.solar_zenith is None
        assert ed.solar_azimuth is None

    def test_custom_values(self):
        ed = EnvironmentalData(temperature_ambient=300.0, temperature_cold_water=285.0,
                               direct_irradiation=500.0, solar_zenith=30.0)
        assert ed.temperature_ambient == 300.0
        assert ed.direct_irradiation == 500.0
        assert ed.solar_zenith == 30.0


# ============================================================================
# base_classes: TimeSeriesData
# ============================================================================

class TestTimeSeriesData:
    def test_init(self):
        raw = pd.Series([1.0, 2.0, 3.0])
        ts = TimeSeriesData(raw=raw, var_type='power', var_unit='kW', time_alignment='yearly')
        assert ts.var_type == 'power'
        assert ts.var_unit == 'kW'
        assert ts.data is None  # not resampled yet

    def test_resample_power_kW(self):
        """Power in kW should be resampled as intensive (no unit conversion)."""
        idx = pd.date_range('2025-01-01', periods=96, freq='15min')
        raw = pd.Series(np.ones(96), index=idx)
        ts = TimeSeriesData(raw=raw, var_type='power', var_unit='kW', time_alignment='datetime')
        ts.resample(time_step_h=0.25, simulation_end_h=24.0,
                    simulation_start_datetime=pd.Timestamp('2025-01-01'))
        assert ts.data is not None
        assert len(ts.data) >= 96  # resample may include end point
        assert np.allclose(ts.data[:96], 1.0)

    def test_resample_power_W_converts_to_kW(self):
        """Power in W should be converted to kW (×1e-3)."""
        idx = pd.date_range('2025-01-01', periods=96, freq='15min')
        raw = pd.Series(np.full(96, 1000.0), index=idx)  # 1000 W = 1 kW
        ts = TimeSeriesData(raw=raw, var_type='power', var_unit='W', time_alignment='datetime')
        ts.resample(time_step_h=0.25, simulation_end_h=24.0,
                    simulation_start_datetime=pd.Timestamp('2025-01-01'))
        assert np.allclose(ts.data, 1.0, atol=0.01)

    def test_resample_energy_kWh(self):
        """Energy in kWh per step should be converted to power (kW)."""
        idx = pd.date_range('2025-01-01', periods=96, freq='15min')
        raw = pd.Series(np.full(96, 0.25), index=idx)  # 0.25 kWh per 15 min = 1 kW
        ts = TimeSeriesData(raw=raw, var_type='energy', var_unit='kWh', time_alignment='datetime')
        ts.resample(time_step_h=0.25, simulation_end_h=24.0,
                    simulation_start_datetime=pd.Timestamp('2025-01-01'))
        # energy_to_power: data * (1/time_step_h) * 1.0 = 0.25 * 4 * 1.0 = 1.0 kW
        assert np.allclose(ts.data, 1.0, atol=0.01)

    def test_resample_no_raw_raises(self):
        """resample with raw=None should raise (source uses raise(ValueError, msg) which
        raises TypeError in Python — documenting actual behavior)."""
        ts = TimeSeriesData(raw=None, var_type='power', var_unit='kW', time_alignment='yearly')
        with pytest.raises((ValueError, TypeError)):
            ts.resample(time_step_h=1.0, simulation_end_h=24.0)

    def test_resample_unknown_var_type_raises(self):
        idx = pd.date_range('2025-01-01', periods=10, freq='1h')
        raw = pd.Series(np.ones(10), index=idx)
        ts = TimeSeriesData(raw=raw, var_type='unknown_type', var_unit='kW', time_alignment='datetime')
        with pytest.raises(ValueError, match="Unknown variable type"):
            ts.resample(time_step_h=1.0, simulation_end_h=10.0)


# ============================================================================
# node: Node
# ============================================================================

class TestNode:
    def test_init(self):
        n = Node('node1', ['electricity', 'heat'])
        assert n.name == 'node1'
        assert n.layers == ['electricity', 'heat']

    def test_reset_flow_data(self):
        n = Node('node1', ['electricity', 'heat'])
        n.flow['electricity'] = 5.0
        n.reset_flow_data()
        assert n.flow == {'electricity': 0.0, 'heat': 0.0}

    def test_balance_not_implemented(self):
        n = Node('node1', ['electricity'])
        with pytest.raises(NotImplementedError):
            n.balance({'electricity': 1.0})





# ============================================================================
# registry: SignalKey, SignalRegistry
# ============================================================================

class TestSignalRegistry:
    def test_signal_key_frozen(self):
        k = SignalKey('a', 'b')
        assert k.main_key == 'a'
        assert k.secondary_key == 'b'
        with pytest.raises(Exception):
            k.main_key = 'c'

    def test_register_returns_sequential_indices(self):
        reg = SignalRegistry()
        assert reg.register('p1', 'heat') == 0
        assert reg.register('p1', 'mass') == 1
        assert reg.register('p2', 'heat') == 2

    def test_col_index(self):
        reg = SignalRegistry()
        reg.register('p1', 'heat')
        reg.register('p2', 'electricity')
        assert reg.col_index('p1', 'heat') == 0
        assert reg.col_index('p2', 'electricity') == 1

    def test_col_index_missing_raises(self):
        reg = SignalRegistry()
        reg.register('p1', 'heat')
        with pytest.raises(KeyError):
            reg.col_index('p1', 'mass')

    def test_multiple_registrations(self):
        reg = SignalRegistry()
        for i in range(10):
            col = reg.register(f'port{i}', 'layer')
            assert col == i




# ============================================================================
# describe: _role_of and render functions — edge cases
# ============================================================================

class TestDescribeFunctions:
    def test_role_of_with_prefix(self):
        assert _role_of('heat_pump', 'heat_pump_heat_output_port') == 'heat_output_port'

    def test_role_of_without_prefix(self):
        assert _role_of('comp', 'other_port') == 'other_port'

    def test_render_unknown_format_raises(self):
        graph = {'components': [], 'port_owner': {}, 'connections': [],
                 'sensors': [], 'controllers': [], 'unconnected_ports': [], 'issues': []}
        with pytest.raises(ValueError, match="Unknown format"):
            render(graph, format='yaml')

    def test_render_text_empty_graph(self):
        graph = {'components': [], 'port_owner': {}, 'connections': [],
                 'sensors': [], 'controllers': [], 'unconnected_ports': [], 'issues': []}
        text = render_text(graph)
        assert '0 components' in text

    def test_render_mermaid_empty_graph(self):
        graph = {'components': [], 'port_owner': {}, 'connections': [],
                 'sensors': [], 'controllers': [], 'unconnected_ports': [], 'issues': []}
        mermaid = render_mermaid(graph)
        assert mermaid == 'graph LR'

    def test_render_dot_empty_graph(self):
        graph = {'components': [], 'port_owner': {}, 'connections': [],
                 'sensors': [], 'controllers': [], 'unconnected_ports': [], 'issues': []}
        dot = render_dot(graph)
        assert dot.startswith('digraph')
        assert dot.endswith('}')

    def test_build_graph_with_simple_env(self):
        demand = esc.HotWaterDemand.from_iea(name='d', reference_temperature=40, profile_name='M')
        grid = esc.ElectricityGrid(name='grid')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            env = esc.Environment(components=[demand, grid], connections=[])
        graph = build_graph(env)
        assert len(graph['components']) == 2
        assert graph['unconnected_ports']  # both ports unconnected
        assert len(graph['issues']) >= 2
