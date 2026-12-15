# Components

## Base classes (`components/base.py`)

::: energy_system_control.components.base.Component
::: energy_system_control.components.base.ExplicitComponent
::: energy_system_control.components.base.ControlledComponent
::: energy_system_control.components.base.ImplicitComponent
::: energy_system_control.components.base.Bus
::: energy_system_control.components.base.Grid
::: energy_system_control.components.base.StorageUnit
::: energy_system_control.components.base.CompositeComponent
::: energy_system_control.components.base.TimeSeriesData

## Controlled components

### Base (`controlled_components/base.py`)

::: energy_system_control.components.controlled_components.base.GenericControlledComponent
::: energy_system_control.components.controlled_components.base.HeatSource

### Heat pumps (`controlled_components/heat_pumps.py`)

::: energy_system_control.components.controlled_components.heat_pumps.HeatPump
::: energy_system_control.components.controlled_components.heat_pumps.HeatPumpConstantEfficiency
::: energy_system_control.components.controlled_components.heat_pumps.HeatPumpLorentzEfficiency

### Other heat sources (`controlled_components/other_heat_sources.py`)

::: energy_system_control.components.controlled_components.other_heat_sources.ResistanceHeater
::: energy_system_control.components.controlled_components.other_heat_sources.GasBoiler

### Combustion engine (`controlled_components/combustion_engine.py`)

::: energy_system_control.components.controlled_components.combustion_engine.InternalCombustionEngine

### Electric (`controlled_components/electric.py`)

::: energy_system_control.components.controlled_components.electric.BatteryCharger

### Emergency flare (`controlled_components/emergency_flare.py`)

::: energy_system_control.components.controlled_components.emergency_flare.EmergencyFlare

## Explicit components

### Demands (`explicit_components/demands.py`)

::: energy_system_control.components.explicit_components.demands.Demand
::: energy_system_control.components.explicit_components.demands.ConstantPowerDemand
::: energy_system_control.components.explicit_components.demands.TimeSeriesDemand
::: energy_system_control.components.explicit_components.demands.ElectricityDemand
::: energy_system_control.components.explicit_components.demands.HotWaterDemand
::: energy_system_control.components.explicit_components.demands.IEAHotWaterDemand

### Producers (`explicit_components/producers.py`)

::: energy_system_control.components.explicit_components.producers.Producer
::: energy_system_control.components.explicit_components.producers.ConstantPowerProducer
::: energy_system_control.components.explicit_components.producers.AnaerobicDigester
::: energy_system_control.components.explicit_components.producers.AnaerobicDigesterFromData

### PV panels (`explicit_components/pv_panels.py`)

::: energy_system_control.components.explicit_components.pv_panels.PVpanel
::: energy_system_control.components.explicit_components.pv_panels.PVpanelFromData
::: energy_system_control.components.explicit_components.pv_panels.PVpanelFromPVGISData
::: energy_system_control.components.explicit_components.pv_panels.PVpanelFromPVGIS
::: energy_system_control.components.explicit_components.pv_panels.PVpanelFromIrradiation

## Composite components

### Batteries (`composite_components/batteries.py`)

::: energy_system_control.components.composite_components.batteries.Battery
::: energy_system_control.components.composite_components.batteries.LithiumIonBattery
::: energy_system_control.components.composite_components.batteries.LeadAcidBattery

### Inverters (`composite_components/inverters.py`)

::: energy_system_control.components.composite_components.inverters.Inverter
::: energy_system_control.components.composite_components.inverters.InverterConverter
::: energy_system_control.components.composite_components.inverters.FixedEfficiencyInverterConverter

## Grids (`grids/grids.py`)

::: energy_system_control.components.grids.grids.ElectricityGrid
::: energy_system_control.components.grids.grids.ColdWaterGrid
::: energy_system_control.components.grids.grids.GasGrid

## Storage units

### Thermal storage (`storage_units/thermal_storage.py`)

::: energy_system_control.components.storage_units.thermal_storage.HotWaterStorage
::: energy_system_control.components.storage_units.thermal_storage.MultiNodeHotWaterTank

### Electric storage (`storage_units/electric_storage.py`)

::: energy_system_control.components.storage_units.electric_storage.BatteryPack
::: energy_system_control.components.storage_units.electric_storage.LithiumIonBatteryPack

### Biogas storage (`storage_units/biogas_storage.py`)

::: energy_system_control.components.storage_units.biogas_storage.BiogasStorage
