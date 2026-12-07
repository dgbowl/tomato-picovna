import importlib
import logging
import sys
from datetime import UTC, datetime
from types import ModuleType
from typing import Annotated, Any, Literal

import numpy as np
import pint
import xarray as xr
from pint import Quantity
from pydantic import BaseModel, model_validator
from pydantic_pint import PydanticPintQuantity
from tomato.driverinterface_3_0 import (
    Attr,
    ModelComponent,
    ModelInterface,
    Settings,
)
from tomato.driverinterface_3_0.decorators import coerce_val
from tomato.driverinterface_3_0.types import Val

pint.set_application_registry(pint.UnitRegistry(autoconvert_offset_to_baseunit=True))
ureg = pint.get_application_registry()
APQHZ = Annotated[
    Quantity, PydanticPintQuantity("Hz", strict=False, ureg=ureg, ser_mode="str")
]

BANDWIDTH_SET = {
    10,
    50,
    100,
    500,
    1_000,
    5_000,
    10_000,
    15_000,
    35_000,
    70_000,
    140_000,
}
POINTS_SET = {
    51,
    101,
    201,
    501,
    1_001,
    2_001,
    5_001,
    10_001,
}
logger = logging.getLogger(__name__)


def estimate_sweep_time(bw: int, npoints: int):
    # Parameters obtained using a curve fit to various npoints & bandwidths
    c0, c1, c2 = [7.17562593e-01, 1.83389054e00, 1.28624374e-04]
    return c0 + npoints * (c1 / bw + c2)


class Sweep(BaseModel, extra="forbid"):
    start: APQHZ
    stop: APQHZ
    points: Literal[*POINTS_SET] | None = None  # ty: ignore
    step: APQHZ | None = None

    @model_validator(mode="after")
    def check_points_or_step(self):
        if self.points is None and self.step is None:
            raise ValueError("Must supply either 'points' or 'step'.")
        if self.points is not None and self.step is not None:
            raise ValueError("Must supply either 'points' or 'step', not both.")
        return self


class Settings(Settings):
    idle_measurement_interval: int | None = None
    lpp_timeout: int = 5
    dllpath: str
    calibration: str | None = None


class DriverInterface(ModelInterface):
    vna: ModuleType

    def __init__(self, settings=None):
        super().__init__(settings)
        logger.debug("setting dllpath to '%s'", self.settings.dllpath)  # ty: ignore
        sys.path.append(self.settings.dllpath)  # ty: ignore
        self.vna = importlib.import_module("vna")


class Component(ModelComponent):
    instrument: Any
    frequency_unit: str = "Hz"
    frequency_min: Quantity
    frequency_max: Quantity

    temperature: Quantity
    bandwidth: Quantity
    power_level: Quantity
    sweep_params: Sweep
    sweep_nports: int
    calibration: str | None

    def __init__(
        self, driver: DriverInterface, name: str, channel: str, **kwargs: dict
    ):
        assert driver.vna is not None
        # Will raise vna.vna.DeviceNotFoundException if channel is incorrect
        self.instrument = driver.vna.Device.open(channel)
        info = self.instrument.getInfo()
        self.frequency_min = Quantity(info.minSweepFrequencyHz, "Hz")
        self.frequency_max = Quantity(info.maxSweepFrequencyHz, "Hz")
        self.bandwidth = Quantity(max(BANDWIDTH_SET), "Hz")
        self.power_level = Quantity("-3 dBm")
        self.sweep_params = Sweep(
            start=self.frequency_min,
            stop=self.frequency_max,
            points=min(POINTS_SET),
        )
        self.sweep_nports = 1
        self.calibration = None
        super().__init__(driver, name, **kwargs)
        self.task_list.put("measure")

    @property
    def _temperature(self) -> float:
        try:
            temp = self.instrument.getTemperature()
        except self.driver.vna.OperationNotSupportedException:  # ty: ignore
            temp = "NaN"
        return float(temp)

    def action_idle(self):
        temp = self._temperature
        self.temperature = Quantity(temp, "celsius")

    def attrs(self, **kwargs: dict) -> dict[str, Attr]:
        attrs_dict = {
            "temperature": Attr(type=Quantity, units="celsius", status=False),
            "bandwidth": Attr(type=Quantity, units="Hz", rw=True),
            "power_level": Attr(type=Quantity, units="dBm", rw=True),
            "sweep_params": Attr(type=Sweep, rw=True, status=True),
            "sweep_nports": Attr(type=int, rw=True, status=True),
            "calibration": Attr(type=str, rw=True, status=False),
        }
        return attrs_dict

    @coerce_val
    def set_attr(self, attr: str, val: Any, **kwargs: dict) -> Val:
        if attr == "bandwidth":
            if val.to("Hz").m not in BANDWIDTH_SET:
                raise ValueError(f"'bandwidth' of {val} is not permitted")
            self.bandwidth = val
        elif attr == "sweep_nports":
            self.sweep_nports = val
        elif attr == "power_level":
            self.power_level = val
        elif attr == "sweep_params":
            logger.critical(f"{val=}")
            self.sweep_params = val
        elif attr == "calibration":
            self.calibration = val
        return val

    def capabilities(self, **kwargs: dict) -> set:
        capabs = {"linear_sweep"}
        return capabs

    def prepare_task(self, task, **kwargs):
        if task.task_params is not None:
            for k, v in task.task_params.items():
                self.set_attr(attr=k, val=v)
        if self.calibration is not None:
            logger.debug("%s: loading calibration '%s'", self.name, self.calibration)
            self.instrument.applyCalibrationFromFile(self.calibration)
        elif self.driver.settings.calibration is not None:  # ty: ignore
            logger.debug(
                "%s: loading calibration '%s'",
                self.name,
                self.driver.settings.calibration,  # ty: ignore
            )
            self.instrument.applyCalibrationFromFile(self.driver.settings.calibration)  # ty: ignore
        else:
            logger.debug("%s: loading factory calibration", self.name)
            self.instrument.loadFactoryCalibration()

    def do_measure(self, **kwargs: dict):
        logger.debug("%s: building a sweep", self.name)
        task_sweep_config = self._build_sweep(self.driver.vna)  # ty: ignore

        logger.debug("%s: performing measurement", self.name)
        coords = {"uts": (["uts"], [datetime.now(UTC).timestamp()])}

        temp = self._temperature
        self.temperature = Quantity(temp, "celsius")
        data_vars = {
            "temperature": (["uts"], [temp], {"units": "celsius"}),
        }
        ret = self.instrument.performMeasurement(task_sweep_config)

        ports = {"S11"} if self.sweep_nports == 1 else {"S11", "S12", "S21", "S22"}

        freq = []
        real = {k: [] for k in ports}
        imag = {k: [] for k in ports}
        for pt in ret:
            freq.append(pt.measurementFrequencyHz)
            for k in ports:
                real[k].append(getattr(pt, k.lower()).real)
                imag[k].append(getattr(pt, k.lower()).imag)
        coords["freq"] = (["freq"], freq, {"units": self.frequency_unit})
        for k in ports:
            data_vars[f"Re({k})"] = (["uts", "freq"], [real[k]])
            data_vars[f"Im({k})"] = (["uts", "freq"], [imag[k]])
        self.last_data = xr.Dataset(
            data_vars=data_vars,
            coords=coords,
        )
        logger.debug("%s: measurement done", self.name)

    def quit(self, **kwargs):
        super().quit()
        # According to PicoVNA 5 Programming guide, to release the device
        # the instrument object should be deleted. There's no .close method.
        if self.instrument is not None:
            logger.debug("%s: deleting device object", self.name)
            instrument = self.instrument
            self.instrument = None
            del instrument

    def _build_sweep(self, vna: ModuleType):
        mc = vna.MeasurementConfiguration()
        if self.sweep_params.step is not None:
            points = np.arange(
                self.sweep_params.start.to("Hz").m,
                self.sweep_params.stop.to("Hz").m + 1,
                step=self.sweep_params.step.to("Hz").m,
            )
        elif self.sweep_params.points is not None:
            points = np.linspace(
                self.sweep_params.start.to("Hz").m,
                self.sweep_params.stop.to("Hz").m,
                num=self.sweep_params.points,
            )
            points = np.around(points)
        logger.debug("%s: adding a section with %d points", self.name, len(points))
        for p in points:
            pt = vna.MeasurementPoint()
            pt.frequencyHz = p
            pt.powerLeveldBm = self.power_level.m
            pt.bandwidthHz = self.bandwidth.m
            mc.addPoint(pt)
        logger.debug("%s: built sweep with %d points", self.name, len(mc.getPoints()))
        return mc
