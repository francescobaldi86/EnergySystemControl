import pytest
import numpy as np
from energy_system_control.core.port import (
    Port, HeatPort, FluidPort, ElectricPort, FuelPort, BiogasPort,
)


# ============================================================================
# Port types
# ============================================================================

class TestPortTypes:
    def test_heat_port(self):
        p = HeatPort('heat_port')
        assert p.name == 'heat_port'
        assert isinstance(p, Port)

    def test_fluid_port(self):
        p = FluidPort('fluid_port')
        assert p.name == 'fluid_port'
        assert isinstance(p, Port)

    def test_electric_port(self):
        p = ElectricPort('elec_port')
        assert p.name == 'elec_port'
        assert isinstance(p, Port)

    def test_fuel_port(self):
        p = FuelPort('fuel_port')
        assert p.name == 'fuel_port'
        assert isinstance(p, Port)

    def test_biogas_port_is_fuel_port(self):
        p = BiogasPort('biogas_port')
        assert isinstance(p, FuelPort)
        assert p.name == 'biogas_port'

    def test_create_port_of_type(self):
        assert isinstance(Port.create_port_of_type('p1', 'heat'), HeatPort)
        assert isinstance(Port.create_port_of_type('p2', 'fluid'), FluidPort)
        assert isinstance(Port.create_port_of_type('p3', 'electricity'), ElectricPort)
        assert isinstance(Port.create_port_of_type('p4', 'fuel'), FuelPort)
        assert isinstance(Port.create_port_of_type('p5', 'biogas'), BiogasPort)

    def test_create_port_of_type_invalid(self):
        with pytest.raises(ValueError, match="not recognized"):
            Port.create_port_of_type('p', 'invalid_type')

# ============================================================================
# port: Port and subclasses — deeper coverage
# ============================================================================

class TestPortDeep:
    def test_reset_flow_data_sets_none(self):
        p = Port('p', ['electricity', 'heat'])
        assert p.flows == {'electricity': None, 'heat': None}
        p.flows['electricity'] = 5.0
        p.reset_flow_data()
        assert p.flows == {'electricity': None, 'heat': None}

    def test_reset_state_value_base_is_noop(self):
        p = Port('p', ['x'])
        p.reset_state_value()  # should not raise

    def test_initialize_base_is_noop(self):
        p = Port('p', ['x'])
        p.initialize(None)  # should not raise

    def test_connect_port_type_mismatch(self):
        hp = HeatPort('hp')
        ep = ElectricPort('ep')
        with pytest.raises(ValueError, match="Port types do not match"):
            hp.connect_port(ep)

    def test_connect_port_already_connected_different(self):
        a = ElectricPort('a')
        b = ElectricPort('b')
        c = ElectricPort('c')
        a.connect_port(b)
        with pytest.raises(ValueError, match="already connected"):
            a.connect_port(c)

    def test_connect_port_same_twice_is_noop(self):
        a = ElectricPort('a')
        b = ElectricPort('b')
        a.connect_port(b)
        a.connect_port(b)  # should not raise
        assert a.connected_port is b

    def test_propagate_port_values(self):
        """Flows propagate with sign flip; None flows don't overwrite."""
        a = ElectricPort('a')
        b = ElectricPort('b')
        a.connect_port(b)
        b.connect_port(a)
        a.flows['electricity'] = 5.0
        a.propagate_port_values()
        assert b.flows['electricity'] == -5.0

    def test_propagate_does_not_overwrite_non_none(self):
        a = ElectricPort('a')
        b = ElectricPort('b')
        a.connect_port(b)
        b.connect_port(a)
        a.flows['electricity'] = 5.0
        b.flows['electricity'] = 3.0  # already set
        a.propagate_port_values()
        assert b.flows['electricity'] == 3.0  # unchanged

    def test_propagate_attributes(self):
        """FluidPort T propagates to connected port."""
        a = FluidPort('a')
        b = FluidPort('b')
        a.connect_port(b)
        b.connect_port(a)
        a.T = 350.0
        a.propagate_port_values()
        assert b.T == 350.0

    def test_heat_port_reset_state(self):
        hp = HeatPort('hp')
        hp.T = 300.0
        hp.reset_state_value()
        assert hp.T is None

    def test_heat_port_initialize(self):
        hp = HeatPort('hp')
        hp.T = 300.0
        hp.initialize(None)
        assert hp.T is None

    def test_fluid_port_layers(self):
        fp = FluidPort('fp')
        assert 'mass' in fp.layers
        assert 'heat' in fp.layers
        assert 'T' in fp.attribute_names

    def test_fuel_port_extra_properties(self):
        fp = FuelPort('fp', ['volume'])
        assert 'mass' in fp.layers
        assert 'chemical_energy' in fp.layers
        assert 'volume' in fp.layers
        assert 'LHV' in fp.attribute_names

    def test_biogas_port_attributes(self):
        bp = BiogasPort('bp')
        assert isinstance(bp, FuelPort)
        assert 'methane_fraction' in bp.attribute_names
        assert 'density' in bp.attribute_names
        assert bp.methane_fraction is None
        assert bp.density is None