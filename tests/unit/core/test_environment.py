
import pytest
import numpy as np
import pandas as pd
import warnings
from datetime import datetime

import energy_system_control as esc


# ============================================================================
# base_environment: Environment — method-level tests
# ============================================================================

class TestEnvironmentMethods:
    """Direct tests for Environment methods beyond what integration tests cover."""

    def _small_env(self, **kwargs):
        demand = esc.HotWaterDemand.from_iea(name='demand_DHW', reference_temperature=40, profile_name='M')
        tank = esc.HotWaterStorage(name='tank', max_temperature=80, tank_volume=200, T_0=45)
        water = esc.ColdWaterGrid(name='water_grid', utility_type='fluid')
        connections = [
            ('demand_DHW_fluid_port', 'tank_hot_water_output_port'),
            ('tank_cold_water_input_port', 'water_grid_fluid_port'),
        ]
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            return esc.Environment(components=[demand, tank, water], connections=connections, **kwargs)

    def test_dedup_duplicate_component_raises(self):
        demand = esc.HotWaterDemand.from_iea(name='dup', reference_temperature=40, profile_name='M')
        demand2 = esc.HotWaterDemand.from_iea(name='dup', reference_temperature=40, profile_name='M')
        with pytest.raises(ValueError, match="Duplicate component name"):
            esc.Environment(components=[demand, demand2])

    def test_dedup_duplicate_sensor_raises(self):
        s1 = esc.TankTemperatureSensor('s', 'tank')
        s2 = esc.TankTemperatureSensor('s', 'tank')
        tank = esc.HotWaterStorage(name='tank', max_temperature=80, tank_volume=200, T_0=45)
        with pytest.raises(ValueError, match="Duplicate sensor name"):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                esc.Environment(components=[tank], sensors=[s1, s2])

    def test_resolve_component_by_name(self):
        env = self._small_env()
        c = env.resolve_component('demand_DHW')
        assert c.name == 'demand_DHW'

    def test_resolve_component_by_object(self):
        env = self._small_env()
        c = env.components['demand_DHW']
        assert env.resolve_component(c) is c

    def test_resolve_component_unknown_raises(self):
        env = self._small_env()
        with pytest.raises(KeyError, match="Unknown component"):
            env.resolve_component('nonexistent')

    def test_resolve_sensor_by_name(self):
        env = self._small_env()
        sensor = esc.TankTemperatureSensor('temp', 'tank')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            env2 = esc.Environment(
                components=list(env.components.values()),
                sensors=[sensor],
                connections=[('demand_DHW_fluid_port', 'tank_hot_water_output_port'),
                             ('tank_cold_water_input_port', 'water_grid_fluid_port')])
        assert env2.resolve_sensor('temp').name == 'temp'

    def test_resolve_sensor_unknown_raises(self):
        env = self._small_env()
        with pytest.raises(KeyError, match="Unknown sensor"):
            env.resolve_sensor('nope')

    def test_resolve_port_by_string(self):
        env = self._small_env()
        p = env.resolve_port('demand_DHW_fluid_port')
        assert p.name == 'demand_DHW_fluid_port'

    def test_resolve_port_by_tuple(self):
        env = self._small_env()
        p = env.resolve_port(('demand_DHW', 'fluid_port'))
        assert p.name == 'demand_DHW_fluid_port'

    def test_resolve_port_unknown_raises(self):
        env = self._small_env()
        with pytest.raises(KeyError, match="Unknown port"):
            env.resolve_port('nonexistent_port')

    def test_connect_duplicate_raises(self):
        env = self._small_env()
        with pytest.raises(ValueError, match="Duplicate connection"):
            env.connect('demand_DHW_fluid_port', 'tank_hot_water_output_port')

    def test_connect_self_raises(self):
        env = self._small_env()
        with pytest.raises(ValueError, match="to itself"):
            env.connect('demand_DHW_fluid_port', 'demand_DHW_fluid_port')

    def test_connect_type_mismatch_raises(self):
        """Connecting ports of different types must raise ValueError."""
        env = self._small_env()
        grid = esc.ElectricityGrid(name='grid')
        env.components['grid'] = grid
        env.create_ports({'grid': grid})
        with pytest.raises(ValueError, match="Port types do not match"):
            env.connect('demand_DHW_fluid_port', 'grid_electricity_port')

    def test_connect_matching_types_succeeds(self):
        """Connecting two electric ports should work."""
        grid1 = esc.ElectricityGrid(name='grid1')
        grid2 = esc.ElectricityGrid(name='grid2')
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            env = esc.Environment(components=[grid1, grid2])
        env.connect('grid1_electricity_port', 'grid2_electricity_port')
        assert env.ports['grid1_electricity_port'].connected_port is env.ports['grid2_electricity_port']

    def test_check_unconnected_ports_warns(self):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter('always')
            demand = esc.HotWaterDemand.from_iea(name='d', reference_temperature=40, profile_name='M')
            esc.Environment(components=[demand])
        assert any('not connected' in str(warning.message) for warning in w)

    def test_check_unconnected_ports_strict_raises(self):
        demand = esc.HotWaterDemand.from_iea(name='d', reference_temperature=40, profile_name='M')
        with pytest.raises(ValueError, match="not connected"):
            esc.Environment(components=[demand], strict_unconnected_ports=True)

    def test_classify_components(self):
        env = self._small_env()
        classified = env.components_classified
        assert any(c.name == 'demand_DHW' for c in classified['ExplicitComponent'])
        assert any(c.name == 'tank' for c in classified['StorageUnit'])
        assert any(c.name == 'water_grid' for c in classified['Grid'])

    def test_create_data_registry(self):
        env = self._small_env()
        env.create_data_registry()
        # Ports registry should have entries for each port-layer pair
        assert len(env.signal_registry_ports._col_to_key) > 0
        # Sensors registry should be empty (no sensors)
        assert len(env.signal_registry_sensors._col_to_key) == 0

    def test_add_component_unknown_type_raises(self):
        env = self._small_env()
        with pytest.raises(ValueError, match="Unknown component type"):
            env.add_component('new', 'NonexistentType')

    def test_to_graph_returns_dict(self):
        env = self._small_env()
        graph = env.to_graph()
        assert 'components' in graph
        assert 'connections' in graph
        assert 'sensors' in graph

    def test_describe_returns_string(self):
        env = self._small_env()
        text = env.describe(print_output=False)
        assert isinstance(text, str)
        assert 'demand_DHW' in text
