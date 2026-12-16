from __future__ import annotations

import datetime
import io
import json
import tempfile
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Literal
from unittest.mock import Mock

import numpy as np
import pytest

from edfio import (
    AnonymizedDateError,
    Bdf,
    BdfSignal,
    Edf,
    EdfAnnotation,
    EdfSignal,
    Patient,
    Recording,
    read_edf,
)
from edfio.edf import _calc_age_in_years, _calculate_num_data_records
from edfio.edf_annotations import (
    _create_annotations_signal,
    _data_records_to_annotations_signal,
)
from edfio.edf_signal import _FloatRange
from tests import TEST_DATA_DIR
from tests.conftest import _Context

EDF_FILE = TEST_DATA_DIR / "short_psg.edf"
EDF_SIGNAL_REFERENCE_FILE = TEST_DATA_DIR / "short_psg_header_reference.json"
SUBSECOND_TEST_FILE = TEST_DATA_DIR / "test_subsecond.edf"


# no idea why, but doing this here once works, but adding it to pytest.ini_options in
# pyproject.toml does not
@pytest.mark.filterwarnings("ignore:The distutils.*:DeprecationWarning")
def test_read_edf():
    edf = read_edf(EDF_FILE)

    if edf._fmt == "EDF":
        assert edf.version == 0
    else:
        assert edf.version == "�BIOSEMI"
    assert edf.local_patient_identification == "X F X Female_33yr"
    assert edf.local_recording_identification == "Startdate 24-APR-1989 X X X"
    assert edf.startdate == datetime.date(1989, 4, 24)
    assert edf.starttime == datetime.time(16, 13, 00)
    assert edf.bytes_in_header_record == 2048
    assert edf.reserved == ""
    assert edf.num_data_records == 10
    assert edf.data_record_duration == 30.0
    assert edf.num_signals == 7

    with EDF_SIGNAL_REFERENCE_FILE.open() as jf:
        reference_signal_headers = json.load(jf)
    assert len(edf.signals) == len(reference_signal_headers)
    for signal_header, reference_signal_header in zip(
        edf.signals, reference_signal_headers
    ):
        for key, reference_value in reference_signal_header.items():
            assert getattr(signal_header, key) == reference_value

    signal_checksums = [
        5786.725274725277,
        -10889.671062271369,
        22995.836874236884,
        109827,
        1028.81,
        11160.999999999998,
        265812,
    ]
    assert len(edf.signals) == len(signal_checksums)
    for signal, checksum in zip(edf.signals, signal_checksums):
        np.testing.assert_approx_equal(signal.data.sum(), checksum)


def sine(duration, f, fs):
    t = np.arange(duration * fs) / fs
    return np.sin(2 * np.pi * f * t)


EDF_IDENTIFICATION_SETTER_TEST_FIELDS = [
    ("local_patient_identification", 80, "dummy-patient-id"),
    ("local_recording_identification", 80, "dummy-recording-id"),
]


@pytest.mark.parametrize(
    ("field_name", "field_length", "value"),
    EDF_IDENTIFICATION_SETTER_TEST_FIELDS,
)
def test_edf_identificationsetter_raises_error_if_field_length_is_exceeded(
    field_name: str,
    field_length: int,
    value: str,
):
    edf = read_edf(EDF_FILE)
    prev_val = getattr(edf, field_name)
    with pytest.raises(ValueError, match="exceeds maximum field length"):
        setattr(edf, field_name, "X" * (field_length + 1))
    assert getattr(edf, field_name) == prev_val


@pytest.mark.parametrize(
    ("field_name", "field_length", "value"),
    EDF_IDENTIFICATION_SETTER_TEST_FIELDS,
)
def test_edf_identificationsetter_sets_raw_data_fields(
    field_name: str,
    field_length: int,
    value: str,
):
    edf = read_edf(EDF_FILE)
    setattr(edf, field_name, value)
    assert getattr(edf, field_name) == value
    assert getattr(edf, "_" + field_name) == value.encode("ascii").ljust(field_length)


@pytest.mark.parametrize(
    ("value", "raw"),
    [
        (datetime.date(1985, 1, 15), b"15.01.85"),
        (datetime.date(2084, 1, 15), b"15.01.84"),
    ],
)
def test_edf_startdate_setter(value: datetime.date, raw: bytes):
    edf = read_edf(EDF_FILE)
    edf.startdate = value
    assert edf.startdate == value
    assert edf._startdate == raw


def test_edf_starttime_setter():
    edf = read_edf(EDF_FILE)

    starttime = datetime.time(20, 10, 42)
    edf.starttime = starttime
    assert edf.starttime == starttime
    assert edf._starttime == b"20.10.42"


def test_edf_init_minimal():
    Edf([EdfSignal(sine(5, 2, 20), 20, physical_range=(-1, 1))])


def test_edf_init_with_negative_data_record_duration():
    with pytest.raises(ValueError, match="must be positive"):
        Edf(
            [EdfSignal(sine(5, 2, 20), 20, physical_range=(-1, 1))],
            data_record_duration=-1,
        )


@pytest.mark.edf
@pytest.mark.parametrize(
    ("num_signals", "num_annotations", "expected"),
    [
        (1, 1, "<Edf 1 signal 1 annotation>"),
        (2, 0, "<Edf 2 signals 0 annotations>"),
        (0, 2, "<Edf 0 signals 2 annotations>"),
    ],
)
def test_edf_repr(num_signals: int, num_annotations: int, expected: str):
    edf = Edf(
        [EdfSignal(np.arange(5), 1)] * num_signals,
        annotations=[EdfAnnotation(0, 1, "A")] * num_annotations,
    )
    assert repr(edf) == expected


@pytest.mark.bdf
@pytest.mark.parametrize(
    ("num_signals", "num_annotations", "expected"),
    [
        (1, 1, "<Bdf 1 signal 1 annotation>"),
        (2, 0, "<Bdf 2 signals 0 annotations>"),
        (0, 2, "<Bdf 0 signals 2 annotations>"),
    ],
)
def test_bdf_repr(num_signals: int, num_annotations: int, expected: str):
    annotations = None
    if num_annotations > 0:
        annotations = [EdfAnnotation(0, 1, "A")] * num_annotations
    edf = Edf([EdfSignal(np.arange(5), 1)] * num_signals, annotations=annotations)
    assert repr(edf) == expected


def test_edf_init_all_parameters():
    local_patient_identification = "X F X Female_33yr"
    local_recording_identification = "Startdate 24-APR-1989 X X X"
    starttime = datetime.time(16, 13, 00)
    data_record_duration = 2.5

    edf = Edf(
        [EdfSignal(sine(5, 2, 20), 20, physical_range=(-1, 1))],
        patient=Patient._from_str(local_patient_identification),
        recording=Recording._from_str(local_recording_identification),
        starttime=starttime,
        data_record_duration=data_record_duration,
    )
    assert len(edf.signals) == 1
    if edf._fmt == "EDF":
        assert edf._version == b"0".ljust(8)
    else:
        assert edf._version == b"\xffBIOSEMI"
    assert edf._local_patient_identification == local_patient_identification.encode(
        "ascii"
    ).ljust(80)
    assert edf._local_recording_identification == local_recording_identification.encode(
        "ascii"
    ).ljust(80)
    assert edf._startdate == b"24.04.89"
    assert edf._starttime == b"16.13.00"
    assert edf._bytes_in_header_record == b"512".ljust(8)
    assert edf._reserved == b"".ljust(44)
    assert edf._data_record_duration == b"2.5".ljust(8)
    assert edf._num_signals == b"1".ljust(4)


def test_edf_init_signals_with_different_durations():
    signals = [
        EdfSignal(sine(6, 2, 20), 20, physical_range=(-1, 1)),
        EdfSignal(sine(5, 2, 20), 20, physical_range=(-1, 1)),
    ]
    with pytest.raises(ValueError, match="Inconsistent signal durations"):
        Edf(signals)


@pytest.mark.parametrize("data_record_duration", [1, 2.5, 5, 10, 20])
def test_data_record_duration_exactly_divides_signal_duration(
    data_record_duration: float,
):
    signals = [EdfSignal(sine(20, 2, 30), 30, physical_range=(-1, 1))]
    Edf(signals, data_record_duration=data_record_duration)


@pytest.mark.parametrize("data_record_duration", [1.5, 21, 40])
def test_data_record_duration_does_not_exactly_divide_signal_duration(
    data_record_duration: float,
):
    signals = [EdfSignal(sine(20, 2, 30), 30, physical_range=(-1, 1))]
    with pytest.raises(ValueError, match="Signal duration .* not exactly divisible"):
        Edf(signals, data_record_duration=data_record_duration)


@pytest.mark.parametrize("annotations", [None, [EdfAnnotation(1, None, "test")]])
def test_read_simd(tmp_file, annotations):
    data = np.tile([-1.0, 0.0, 1.0], 65)
    signals = [EdfSignal(data, 3), EdfSignal(-data, 3)]
    raw = Edf(signals, annotations=annotations).to_bytes()
    tmp_file.write_bytes(raw)
    for source in (raw, tmp_file, io.BytesIO(raw)):
        loaded = read_edf(source, simd=True)
        for actual, expected in zip(loaded.signals, signals):
            np.testing.assert_array_equal(actual.digital, expected.digital)
        assert loaded.to_bytes() == raw


def test_large_simd_roundtrip(tmp_file, monkeypatch):
    rng = np.random.default_rng(123)
    signals = []
    for width in (3, 257, 257, 257, 257, 17):
        samples = rng.integers(
            _Context.digital_range[0],
            _Context.digital_range[1] + 1,
            4201 * width,
            dtype=EdfSignal._digital_dtype,
        )
        signals.append(
            EdfSignal.from_digital(samples, width, physical_range=(-3.5, 7.25))
        )
    raw = Edf(signals, annotations=[EdfAnnotation(1, None, "event")]).to_bytes()
    tmp_file.write_bytes(raw)
    loaded = read_edf(tmp_file, simd=True)
    actual = [s.data for s in loaded.signals]
    monkeypatch.setattr("edfio.edf._native", None)
    monkeypatch.setattr("edfio.edf_signal._native", None)
    for sig, original, physical in zip(loaded.signals, signals, actual):
        np.testing.assert_array_equal(sig.digital, original.digital)
        assert physical.tobytes() == original.data.tobytes()
        assert not physical.flags.writeable
    assert loaded.to_bytes() == raw


@pytest.mark.edf
@pytest.mark.parametrize("widths", [(4, 7, 7, 13), (64,) * 256])
def test_edf_out(tmp_file, monkeypatch, widths):
    import edfio.edf as module

    raw = Edf(
        [EdfSignal(np.arange(20 * w), w) for w in widths],
        annotations=[EdfAnnotation(1, None, "event")],
    ).to_bytes()
    tmp_file.write_bytes(raw)
    buf = np.full(len(raw) // 2, -1, dtype=np.int16)
    rec = read_edf(tmp_file, simd=True, out=buf)
    assert rec.to_bytes() == raw
    assert all(np.shares_memory(buf, s.digital) for s in rec.signals)
    assert buf[-1] == -1

    buf.fill(-1)
    monkeypatch.setattr(module, "_MIN_PREADV_BYTES", 0)
    assert read_edf(tmp_file, simd=True, out=buf).to_bytes() == raw

    def read_into(fd, offset, out, widths):
        out[:] = buf[: out.size]
        return True

    monkeypatch.setattr(module, "_native", SimpleNamespace(read_edf=read_into))
    assert read_edf(tmp_file, simd=True).to_bytes() == raw
    with pytest.raises(ValueError, match="requires"):
        read_edf(tmp_file, out=buf)
    with pytest.raises(ValueError, match="too small"):
        read_edf(tmp_file, simd=True, out=np.empty(1, dtype=np.int16))
    with pytest.raises(ValueError, match="writable"):
        read_edf(tmp_file, simd=True, out=buf[::2])


def test_large_signal_conversion(monkeypatch):
    samples = np.arange(16385, dtype=np.float64) - 8192.5
    samples.setflags(write=False)
    bounds = (-16384, 16383)

    def convert(data):
        return EdfSignal(data, 256, physical_range=bounds, digital_range=bounds).digital

    expected = np.rint(samples).astype(EdfSignal._digital_dtype)
    np.testing.assert_array_equal(convert(samples), expected)
    refused = Mock(return_value=False)
    monkeypatch.setattr("edfio.edf_signal._native", SimpleNamespace(convert=refused))
    np.testing.assert_array_equal(convert(samples), expected)
    np.testing.assert_array_equal(convert(samples[::2]), expected[::2])
    np.testing.assert_array_equal(convert(samples.astype(np.float32)), expected)
    refused.assert_called_once()


@pytest.mark.bdf
def test_bdf_packed_samples():
    values = np.array([-8388608, -1, 0, 0x123456, 8388607, -2], dtype=np.int32)
    signal = BdfSignal.from_digital(values, 3)
    bdf = Bdf([signal])
    expected = b"".join(int(v).to_bytes(3, "little", signed=True) for v in values)
    assert bdf.to_bytes()[bdf.bytes_in_header_record :] == expected
    assert signal.data.dtype == np.float64
    assert not signal.data.flags.writeable
    np.testing.assert_array_equal(signal.data, values)


def test_read_write_roundtrip(tmp_file: Path):
    edf = read_edf(EDF_FILE)
    edf.write(tmp_file)
    assert tmp_file.read_bytes() == EDF_FILE.read_bytes()


@pytest.mark.parametrize("data_record_duration", [0.5, 1, 2.5, 5])
def test_write_read_roundtrip(tmp_file: Path, data_record_duration: float):
    signals = [
        EdfSignal(sine(5, 2, 30), 30, physical_range=(-1, 1), label="sine fs=30Hz"),
        EdfSignal(sine(5, 2, 20), 20, physical_range=(-1, 1), label="sine fs=20Hz"),
    ]
    edf = Edf(signals, data_record_duration=data_record_duration)
    edf.write(tmp_file)

    loaded_edf = read_edf(tmp_file)
    assert len(loaded_edf.signals) == len(signals)
    for loaded_signal, reference_signal in zip(loaded_edf.signals, signals):
        assert loaded_signal.sampling_frequency == reference_signal.sampling_frequency
    assert edf.data_record_duration == data_record_duration


@pytest.mark.parametrize("signal_scale", [0.000001, 0.001, 1, 1000, 1000000])
def test_write_read_roundtrip_signal_tolerance(tmp_file: Path, signal_scale: float):
    signals = [
        EdfSignal(
            sine(1, 5, 3000) * signal_scale,
            sampling_frequency=30,
            physical_range=(-signal_scale, signal_scale),
            digital_range=_Context.digital_range,
        ),
    ]
    edf = Edf(signals)
    edf.write(tmp_file)

    loaded_edf = read_edf(tmp_file)
    assert len(loaded_edf.signals) == len(signals)
    for loaded_signal, reference_signal in zip(loaded_edf.signals, signals):
        tolerance = np.ptp(reference_signal.data) * 2**-_Context.bits
        np.testing.assert_allclose(
            loaded_signal.data,
            reference_signal.data,
            atol=tolerance,
        )


def test_physical_values_are_mapped_to_digital_values_with_minimal_error(
    tmp_file: Path,
):
    data = [3.0, 5.49, 8.5, 1.51, -2.51, -4.5, -2.49]
    expected_result = np.round(data)
    signals = [
        EdfSignal(
            data=np.asarray(data, dtype="float64"),
            sampling_frequency=1,
            physical_range=_FloatRange(*_Context.digital_range),
        )
    ]
    Edf(signals).write(tmp_file)
    read_back_edf = read_edf(tmp_file)
    np.testing.assert_array_equal(read_back_edf.signals[0].data, expected_result)


def test_edf_labels_property():
    edf = read_edf(EDF_FILE)
    with EDF_SIGNAL_REFERENCE_FILE.open() as jf:
        reference_labels = tuple(s["label"] for s in json.load(jf))
    assert edf.labels == reference_labels


def test_edf_get_signal_valid_label():
    edf = read_edf(EDF_FILE)
    label = "EMG submental"
    signal = edf.get_signal(label)
    assert signal.label == label
    assert signal.sampling_frequency == 1
    assert signal.physical_min == -5
    assert signal.physical_max == 5


def test_edf_get_signal_nonexistent_label():
    edf = read_edf(EDF_FILE)
    with pytest.raises(ValueError, match="No signal with label"):
        edf.get_signal("some nonexistent label")


def test_edf_get_signal_ambiguous_label():
    label = "Flow Patient"
    edf = Edf(
        [
            EdfSignal(np.arange(10), 1, label=label),
            EdfSignal(np.arange(10), 1, label=label),
        ]
    )
    with pytest.raises(ValueError, match=r"Ambiguous label .* indices \[0, 1\]"):
        edf.get_signal(label)


def test_annotations_sharing_timekeeping_onset():
    signal = _data_records_to_annotations_signal(
        [b"+0.125\x14\x14A\x14B\x14\x00"], EdfSignal, 1
    )
    edf = Edf([EdfSignal(np.arange(2), 2), signal])
    assert edf.annotations == (EdfAnnotation(0, None, "A"), EdfAnnotation(0, None, "B"))
    with pytest.raises(ValueError, match="No signal with label"):
        edf.get_signal(signal.label)


def test_readonly_samples_round_to_even():
    data = np.array([0.5, 1.5, 2.5, 3.5])
    data.setflags(write=False)
    signal = EdfSignal(data, 1, physical_range=(0, 4), digital_range=(-2, 2))
    np.testing.assert_array_equal(signal.digital, [-2, 0, 0, 2])


@pytest.mark.parametrize(
    "field_name",
    [
        "version",
        "bytes_in_header_record",
        "reserved",
        "num_data_records",
        "num_signals",
    ],
)
def test_edf_field_cannot_be_set_publicly(field_name: str):
    edf = read_edf(EDF_FILE)
    with pytest.raises(AttributeError, match="can't set attribute|has no setter"):
        setattr(edf, field_name, None)


def test_edf_signal_requiring_rounding_in_physical_max_is_written_and_read_correctly(
    tmp_file: Path,
):
    signal = EdfSignal(np.arange(10), 1, physical_range=(0, 10.123456789))
    edf = Edf(signals=[signal])
    edf.write(tmp_file)
    loaded_signal = read_edf(tmp_file).signals[0]
    np.testing.assert_equal(loaded_signal.data, signal.data)


@pytest.mark.parametrize(
    ("birthdate", "reference_date", "expected_age"),
    [
        (datetime.date(1990, 5, 15), datetime.date(2020, 10, 20), 30),
        (datetime.date(1990, 5, 15), datetime.date(2020, 3, 10), 29),
    ],
)
def test_calc_age_in_years(
    birthdate: datetime.date,
    reference_date: datetime.date,
    expected_age: int,
):
    assert _calc_age_in_years(birthdate, reference_date) == expected_age


def test_edf_anonymized_default(tmp_file: Path):
    edf = read_edf(EDF_FILE)
    edf_anon = edf.copy()
    edf_anon.anonymize()
    assert edf_anon.local_patient_identification == "X X X X"
    assert edf.local_patient_identification == "X F X Female_33yr"
    assert edf_anon.local_recording_identification == "Startdate X X X X"
    assert edf.local_recording_identification == "Startdate 24-APR-1989 X X X"
    edf_anon.write(tmp_file)
    assert tmp_file.read_bytes() == EDF_FILE.read_bytes().replace(
        b"X F X Female_33yr",
        b"X X X X          ",
    ).replace(
        b"Startdate 24-APR-1989 X X X",
        b"Startdate X X X X          ",
    ).replace(
        b"24.04.89",
        b"01.01.85",
    ).replace(
        b"16.13.00",
        b"00.00.00",
    )


@pytest.mark.parametrize(
    ("keep_age", "keep_sex", "keep_starttime"),
    [
        (False, True, False),
        (True, False, False),
        (False, False, True),
        (True, True, False),
        (False, True, True),
        (True, False, True),
        (True, True, True),
    ],
)
def test_edf_anonymized_keep_flags(
    *,
    keep_age: bool,
    keep_sex: bool,
    keep_starttime: bool,
):
    edf = read_edf(SUBSECOND_TEST_FILE)  # this file has a birthdate
    original_age = _calc_age_in_years(edf.patient.birthdate, edf.recording.startdate)
    original_sex = edf.patient.sex
    original_starttime = edf.starttime

    edf_anon = edf.copy()
    edf_anon.anonymize(
        keep_age=keep_age, keep_sex=keep_sex, keep_starttime=keep_starttime
    )

    # check that original is unchanged
    assert edf.local_patient_identification == "X F 20-JAN-1998 X,X"
    assert edf.local_recording_identification == "Startdate 24-JAN-2020 X X X"

    # check that identifying information is always anonymized
    assert edf_anon.patient.code == "X"
    assert edf_anon.patient.name == "X"
    if keep_age:  # literal "01-JAN-1985" in the header field
        assert edf_anon.recording.startdate == datetime.date(1985, 1, 1)
    else:  # "X" in the header field (which is interpreted as 01-JAN-1985 internally)
        with pytest.raises(AnonymizedDateError):
            edf_anon.recording.startdate
    assert edf_anon.recording.hospital_administration_code == "X"
    assert edf_anon.recording.investigator_technician_code == "X"
    assert edf_anon.recording.equipment_code == "X"

    # check what was preserved
    if keep_sex:
        assert edf_anon.patient.sex == original_sex
    else:
        assert edf_anon.patient.sex == "X"

    if keep_starttime:
        assert edf_anon.starttime == original_starttime
    else:
        assert edf_anon.starttime == datetime.time(0, 0, 0)

    if keep_age:
        assert edf_anon.patient.birthdate.month == 1
        assert edf_anon.patient.birthdate.day == 1
        anonymized_age = _calc_age_in_years(
            edf_anon.patient.birthdate, edf_anon.recording.startdate
        )
        assert anonymized_age == original_age


def test_edf_anonymize_already_anonymized():
    edf = read_edf(SUBSECOND_TEST_FILE)  # this file has a birthdate
    # first anonymize without keeping age (birthdate becomes "X")
    edf.anonymize()

    # verify birthdate is anonymized
    with pytest.raises(AnonymizedDateError):
        edf.patient.birthdate

    # now anonymize again with keep_age=True
    edf.anonymize(keep_age=True)

    # birthdate should still be anonymized (None)
    with pytest.raises(AnonymizedDateError):
        edf.patient.birthdate

    assert edf.recording.startdate == datetime.date(1985, 1, 1)


def test_read_edf_str():
    assert read_edf(str(EDF_FILE)).num_signals == 7


def test_read_edf_expanduser():
    with pytest.raises(FileNotFoundError, match="^[^~]*$"):
        read_edf("~/edfio_testfile_that_should_not_exist.edf")


@pytest.mark.parametrize("mode", ["rb", "r+b"])
def test_read_edf_file_object(mode):
    with EDF_FILE.open(mode) as edf_file:
        assert read_edf(edf_file).num_signals == 7


def test_read_edf_bytes():
    assert read_edf(EDF_FILE.read_bytes()).num_signals == 7


@pytest.mark.parametrize("prefix", [b"", b"prefix"])
def test_read_edf_bytes_io(prefix):
    raw = EDF_FILE.read_bytes()
    stream = io.BytesIO(prefix + raw)
    stream.seek(len(prefix))
    edf = read_edf(stream)
    assert stream.tell() == len(prefix) + len(raw)
    stream.close()
    assert edf.to_bytes() == read_edf(raw).to_bytes()


def test_read_edf_spooled_temporary_file():
    with tempfile.SpooledTemporaryFile(mode="w+b") as file:
        file.write(EDF_FILE.read_bytes())
        file.seek(0)
        assert read_edf(file).num_signals == 7


def test_read_edf_writable_file_raises_error(tmp_file: Path):
    with pytest.raises(io.UnsupportedOperation, match="read"):
        with tmp_file.open("wb") as edf_file:
            assert read_edf(edf_file)


def test_write_edf_str(tmp_file: Path):
    read_edf(EDF_FILE).write(str(tmp_file))
    assert tmp_file.read_bytes() == EDF_FILE.read_bytes()


def test_write_edf_file_object(tmp_file: Path):
    with tmp_file.open("wb") as edf_file:
        read_edf(EDF_FILE).write(edf_file)
    assert tmp_file.read_bytes() == EDF_FILE.read_bytes()


def test_write_edf_bytes_io():
    stream = io.BytesIO()
    read_edf(EDF_FILE).write(stream)
    stream.seek(0)
    assert stream.read() == EDF_FILE.read_bytes()


def test_write_and_read_edf_with_non_ascii_characters_in_path(tmp_file: Path):
    tmp_file = tmp_file.with_stem("带 Annotation 的 EDF 文件")
    Edf([EdfSignal(np.arange(10), 1)]).write(tmp_file)
    read_edf(tmp_file)


@pytest.mark.parametrize("data_record_duration", [0.1, 0.3, 0.5, 1.5])
def test_write_edf_with_non_integer_seconds_duration(
    tmp_file: Path,
    data_record_duration: float,
):
    edf = Edf([EdfSignal(np.arange(15), 10)], data_record_duration=data_record_duration)
    edf.write(tmp_file)
    assert read_edf(tmp_file).data_record_duration == data_record_duration


def test_edf_to_bytes():
    assert read_edf(EDF_FILE).to_bytes() == EDF_FILE.read_bytes()


def test_edf_drop_signals_by_indices():
    edf = read_edf(EDF_FILE)
    edf_reduced = edf.copy()
    edf_reduced.drop_signals([0, 2, 4, 5])
    assert edf.num_signals == 7
    assert edf_reduced.num_signals == 3
    assert edf_reduced.bytes_in_header_record == 1024
    assert edf_reduced.labels == ("EEG Pz-Oz", "Resp oro-nasal", "Event marker")


def test_edf_drop_signals_by_labels():
    edf = read_edf(EDF_FILE)
    edf.drop_signals(["Event marker", "EMG submental", "EEG Fpz-Cz"])
    assert edf.num_signals == 4
    assert edf.bytes_in_header_record == 1280
    assert edf.labels == (
        "EEG Pz-Oz",
        "EOG horizontal",
        "Resp oro-nasal",
        "Temp rectal",
    )


def test_edf_drop_signals_by_single_label_given_by_string():
    edf = read_edf(EDF_FILE)
    edf.drop_signals("Event marker")
    assert edf.num_signals == 6
    assert edf.bytes_in_header_record == 7 * 256
    assert edf.labels == (
        "EEG Fpz-Cz",
        "EEG Pz-Oz",
        "EOG horizontal",
        "Resp oro-nasal",
        "EMG submental",
        "Temp rectal",
    )


def test_edf_drop_signals_by_indices_and_labels():
    edf = read_edf(EDF_FILE)
    edf.drop_signals(["Event marker", 1, 5, "EMG submental", 0])
    assert edf.num_signals == 2
    assert edf.bytes_in_header_record == 768
    assert edf.labels == ("EOG horizontal", "Resp oro-nasal")


@pytest.mark.parametrize("drop", [[-1], [7], ["invalid-label"], [1, 2, "invalid"]])
def test_edf_drop_signals_invalid_identifier_raises_error(drop: list[int | str]):
    edf = read_edf(EDF_FILE)
    with pytest.raises(ValueError, match="No signal found with index/label"):
        edf.drop_signals(drop)


def test_edf_drop_signals_removes_all_occurences_for_signals_with_identical_labels():
    edf = Edf(
        [
            EdfSignal(np.arange(2), 1, label=label)
            for label in ("Flow", "ECG", "SpO2", "Flow")
        ],
    )
    edf.drop_signals(["Flow"])
    assert edf.labels == ("ECG", "SpO2")


def test_edf_drop_signals_works_if_signal_is_selected_by_both_index_and_label():
    edf = read_edf(EDF_FILE)
    edf.drop_signals(["Event marker", 6])
    assert edf.num_signals == 6


def test_edf_slice_between_seconds():
    edf = Edf(
        [
            EdfSignal(np.arange(32), 8, physical_range=_Context.digital_range),
            EdfSignal(np.arange(64), 16, physical_range=_Context.digital_range),
            EdfSignal(np.arange(1024), 256, physical_range=_Context.digital_range),
        ],
    )
    edf.slice_between_seconds(2, 3)
    for signal in edf.signals:
        assert len(signal._digital) == signal.sampling_frequency
    np.testing.assert_array_equal(edf.signals[0].data, np.arange(16, 24))
    np.testing.assert_array_equal(edf.signals[1].data, np.arange(32, 48))
    np.testing.assert_array_equal(edf.signals[2].data, np.arange(512, 768))


def test_edf_slice_between_seconds_modifies_header_fields():
    edf = Edf(
        [EdfSignal(np.arange(1200 * 10), 10)],
        recording=Recording(startdate=datetime.date(1999, 12, 31)),
        starttime=datetime.time(23, 55, 44, 55555),
        annotations=(),
    )
    edf.slice_between_seconds(600 + 0.1, 900 + 0.1)
    assert edf.startdate == datetime.date(2000, 1, 1)
    assert edf.starttime == datetime.time(0, 5, 44, 155555)
    assert edf.num_data_records == 300


@pytest.mark.parametrize(("start", "stop"), [(2, 4.5), (2.5, 4)])
def test_edf_slice_between_seconds_not_coinciding_with_sample_times_raises_error(
    start: float,
    stop: float,
):
    edf = Edf([EdfSignal(np.zeros(10), 1), EdfSignal(np.zeros(20), 2)])
    with pytest.raises(ValueError, match="is not a sample time of signal"):
        edf.slice_between_seconds(start, stop)


def test_edf_slice_between_seconds_excludes_stop_sample():
    edf = Edf([EdfSignal(np.arange(10), 1, digital_range=(0, 9))])
    edf.slice_between_seconds(2, 5)
    np.testing.assert_array_equal(edf.signals[0].data, np.arange(2, 5))


def test_edf_slice_between_seconds_shifts_annotation_onsets(tmp_file: Path):
    edf = Edf(
        [EdfSignal(np.zeros(10), 1)],
        annotations=(
            EdfAnnotation(3, None, ""),
            EdfAnnotation(4.7, None, ""),
            EdfAnnotation(5.1234567, None, ""),
        ),
    )
    edf.slice_between_seconds(2, 8)
    edf.write(tmp_file)
    edf_sliced = read_edf(tmp_file)
    assert [ann.onset for ann in edf_sliced.annotations] == [1, 2.7, 3.1234567]


def test_edf_slice_between_seconds_does_not_shift_legacy_startdate_when_edfplus_startdate_is_anonymized():
    edf = Edf([EdfSignal(np.zeros(48), 1 / 3600)])
    edf.slice_between_seconds(36 * 3600, 37 * 3600)
    with pytest.raises(AnonymizedDateError, match="startdate is not available"):
        edf.startdate
    assert edf._startdate == b"01.01.85"


@pytest.mark.parametrize(("start", "stop"), [(-1, 5), (-1, 11), (5, 11)])
def test_edf_slice_between_seconds_times_outside_recording_raise_error(
    start: float,
    stop: float,
):
    edf = Edf([EdfSignal(np.zeros(10), 1)])
    with pytest.raises(ValueError, match="invalid slice time"):
        edf.slice_between_seconds(start, stop)


def test_edf_slice_between_seconds_drops_annotations_starting_outside_limits(
    tmp_file: Path,
):
    edf = Edf(
        [EdfSignal(np.zeros(10), 1)],
        annotations=(
            EdfAnnotation(2, None, ""),
            EdfAnnotation(2.999, None, ""),
            EdfAnnotation(3, 1, "an annotation"),
            EdfAnnotation(5, None, "another annotation"),
            EdfAnnotation(7.999, 2, "the last annotation"),
            EdfAnnotation(8, None, ""),
        ),
    )
    edf.slice_between_seconds(3, 8)
    edf.write(tmp_file)
    edf_sliced = read_edf(tmp_file)
    assert edf_sliced.annotations == (
        EdfAnnotation(0, 1, "an annotation"),
        EdfAnnotation(2, None, "another annotation"),
        EdfAnnotation(4.999, 2, "the last annotation"),
    )


def test_edf_slice_between_seconds_keep_all_annotations(tmp_file: Path):
    edf = Edf(
        [EdfSignal(np.zeros(10), 1)],
        annotations=(
            EdfAnnotation(2, None, ""),
            EdfAnnotation(3, None, ""),
            EdfAnnotation(7, None, ""),
            EdfAnnotation(8, None, ""),
        ),
    )
    edf.slice_between_seconds(3, 7, keep_all_annotations=True)
    edf.write(tmp_file)
    edf_sliced = read_edf(tmp_file)
    assert [a.onset for a in edf_sliced.annotations] == [-1, 0, 4, 5]


def test_edf_slice_between_annotations():
    edf = Edf(
        [EdfSignal(np.zeros(10), 1)],
        annotations=(
            EdfAnnotation(2, None, "task start"),
            EdfAnnotation(7, None, "task end"),
        ),
    )
    edf.slice_between_annotations("task start", "task end")
    assert edf.starttime == datetime.time(0, 0, 2)
    assert edf.duration == 5


def test_edf_slice_between_annotations_keep_all_annotations(tmp_file: Path):
    edf = Edf(
        [EdfSignal(np.zeros(10), 1)],
        annotations=(
            EdfAnnotation(2, None, ""),
            EdfAnnotation(3, None, "task start"),
            EdfAnnotation(7, None, "task end"),
            EdfAnnotation(8, None, ""),
        ),
    )
    edf.slice_between_annotations(
        "task start",
        "task end",
        keep_all_annotations=True,
    )
    edf.write(tmp_file)
    edf_sliced = read_edf(tmp_file)
    assert [a.onset for a in edf_sliced.annotations] == [-1, 0, 4, 5]


@pytest.mark.parametrize(
    ("start_text", "stop_text"),
    [
        ("invalid", "task end"),
        ("task start", "invalid"),
        ("invalid", "also invalid"),
    ],
)
def test_edf_slice_between_annotations_raises_error_for_invalid_text(
    start_text: str,
    stop_text: str,
):
    edf = Edf(
        [EdfSignal(np.zeros(10), 1)],
        annotations=(
            EdfAnnotation(2, None, "task start"),
            EdfAnnotation(7, None, "task end"),
        ),
    )
    with pytest.raises(ValueError, match="No annotation found with text"):
        edf.slice_between_annotations(start_text, stop_text)


def test_edf_slice_between_annotations_raises_error_for_ambiguous_text():
    edf = Edf(
        [EdfSignal(np.zeros(10), 1)],
        annotations=(
            EdfAnnotation(2, None, "task start"),
            EdfAnnotation(3, None, "task start"),
            EdfAnnotation(7, None, "task end"),
        ),
    )
    with pytest.raises(ValueError, match="Ambiguous annotation text"):
        edf.slice_between_annotations("task start", "task end")


def test_edf_slice_between_annotations_works_for_multiple_annotation_signals():
    edf = Edf(
        [
            EdfSignal(np.zeros(10), 1),
            _create_annotations_signal(
                [
                    EdfAnnotation(2, None, "task start"),
                    EdfAnnotation(5, None, "something"),
                ],
                num_data_records=10,
                data_record_duration=1,
                signal_class=EdfSignal,
            ),
            _create_annotations_signal(
                [
                    EdfAnnotation(4, None, "something else"),
                    EdfAnnotation(8, None, "task end"),
                ],
                num_data_records=10,
                data_record_duration=1,
                with_timestamps=False,
                signal_class=EdfSignal,
            ),
        ],
    )
    edf.slice_between_annotations("task start", "task end")
    assert edf.annotations == (
        EdfAnnotation(0, None, "task start"),
        EdfAnnotation(2, None, "something else"),
        EdfAnnotation(3, None, "something"),
    )


def test_edf_slice_between_seconds_keeps_annotations_at_subsecond_start():
    edf = Edf(
        [EdfSignal(np.zeros(20), 2)],
        annotations=(
            EdfAnnotation(3, None, ""),
            EdfAnnotation(3.5, None, ""),
            EdfAnnotation(3.7, None, ""),
            EdfAnnotation(4, None, ""),
        ),
    )
    edf.slice_between_seconds(3.5, 5.5)
    assert [ann.onset for ann in edf.annotations] == [0, 0.2, 0.5]


@pytest.mark.parametrize("data_record_duration", [1 / 4, 1 / 2, 2, 4])
def test_writing_edfplus_works_with_data_record_duration_different_from_1(
    data_record_duration: float,
):
    edf = Edf(
        [EdfSignal(np.arange(144), 12)],
        annotations=(),
        data_record_duration=data_record_duration,
    )
    edf.to_bytes()


@pytest.mark.parametrize(
    ("signal_duration", "data_record_duration", "result"),
    [
        (11, 1, 11),
        (1.1, 0.1, 11),
        (1.01, 0.01, 101),
        (1.001, 0.001, 1001),
        (1.0001, 0.0001, 10001),
        (1.00001, 0.00001, 100001),
        (1.000001, 0.000001, 1000001),
        (1.0000001, 0.0000001, 10000001),
        (1, 1 / 3, 3),
        (1, 1 / 333333, 333333),
    ],
)
def test_calculate_num_data_records(
    signal_duration: float,
    data_record_duration: float,
    result: int,
):
    assert _calculate_num_data_records(signal_duration, data_record_duration) == result


@pytest.mark.parametrize(
    "startdate",
    [
        datetime.date(1984, 12, 31),
        datetime.date(2085, 1, 1),
    ],
)
def test_startdate_outside_edf_compatible_range_raises_error(startdate: datetime.date):
    with pytest.raises(ValueError, match="EDF only allows dates from 1985 to 2084"):
        Edf([EdfSignal(np.arange(2), 1)], recording=Recording(startdate=startdate))


def test_edf_with_only_annotations_can_be_written(tmp_file: Path):
    annotations = (
        EdfAnnotation(0, 30, "Sleep Stage W"),
        EdfAnnotation(30, 150, "Sleep Stage N1"),
        EdfAnnotation(180, 60, "Sleep Stage N2"),
    )
    Edf([], annotations=annotations).write(tmp_file)
    edf = read_edf(tmp_file)
    assert edf.bytes_in_header_record == 512
    assert edf.reserved == f"{edf._fmt}+C"
    assert edf.data_record_duration == 0
    assert edf.num_signals == 0
    assert edf._total_num_signals == 1
    assert edf.num_data_records == 1
    assert edf.annotations == annotations


def test_edf_with_only_annotations_nonzero_data_record_duration():
    with pytest.raises(ValueError, match="Data record duration must be zero"):
        Edf([], annotations=(EdfAnnotation(0, 10, "ann 1"),), data_record_duration=20)


def test_edf_without_signals_or_annotations_cannot_be_created():
    with pytest.raises(ValueError, match="must contain either signals or annotations"):
        Edf([])


def test_get_starttime_from_file_with_reserved_field_indicating_edfplus_but_no_annotations_signal(
    tmp_file: Path,
):
    starttime = datetime.time(22, 33, 44)
    edf = Edf([EdfSignal(np.arange(2), 1)], starttime=starttime)
    edf._reserved = b"EDF+C".ljust(44)
    edf.write(tmp_file)
    assert read_edf(tmp_file).starttime == starttime


def test_drop_signals_keeps_position_of_annotation_signals():
    edf = Edf(
        signals=[
            EdfSignal(np.arange(2), 1, label="EEG 1"),
            EdfSignal(np.arange(2), 1, label="EEG 2"),
            _create_annotations_signal(
                [EdfAnnotation(0, None, "ann 1")],
                num_data_records=2,
                data_record_duration=1,
                signal_class=EdfSignal,
            ),
            EdfSignal(np.arange(2), 1, label="EEG 3"),
            EdfSignal(np.arange(2), 1, label="EEG 4"),
            _create_annotations_signal(
                [EdfAnnotation(0.25, None, "ann 2")],
                num_data_records=2,
                data_record_duration=1,
                with_timestamps=False,
                signal_class=EdfSignal,
            ),
            EdfSignal(np.arange(2), 1, label="EEG 5"),
        ],
    )
    edf.drop_signals([0, 3])
    assert edf.labels == ("EEG 2", "EEG 3", "EEG 5")
    assert edf._signals[1].label == f"{edf._fmt} Annotations"
    assert edf._signals[3].label == f"{edf._fmt} Annotations"
    assert edf.annotations == (
        EdfAnnotation(0, None, "ann 1"),
        EdfAnnotation(0.25, None, "ann 2"),
    )


@pytest.mark.parametrize(
    ("num_samples", "fs"),
    [
        (1000, 100),
        (100, 10),
        (200, 20),
        (30, 3),
    ],
)
def test_append_signals_single(num_samples: int, fs: int):
    edf = Edf([EdfSignal(np.arange(100), 10), EdfSignal(np.arange(50), 5)])
    new_signal = EdfSignal(np.arange(num_samples), fs)
    edf.append_signals(new_signal)
    assert edf.num_signals == 3
    assert edf.signals[2] == new_signal


def test_append_signals_multiple():
    edf = Edf(
        [
            EdfSignal(np.arange(100), 10),
            EdfSignal(np.arange(50), 5),
        ]
    )
    new_signals = [
        EdfSignal(np.arange(100), 10),
        EdfSignal(np.arange(30), 3),
    ]
    edf.append_signals(new_signals)
    assert edf.num_signals == 2 + len(new_signals)
    for actual, expected in zip(new_signals, edf.signals[2:]):
        assert actual == expected


def test_append_signals_appends_after_last_ordinary_signal():
    edf = Edf(
        [
            EdfSignal(np.arange(3), 1, label="S1"),
            EdfSignal(np.arange(3), 1, label="S2"),
            _create_annotations_signal(
                (),
                data_record_duration=1,
                signal_class=EdfSignal,
                num_data_records=3,
                with_timestamps=True,
            ),
            EdfSignal(np.arange(3), 1, label="S3"),
            _create_annotations_signal(
                (),
                data_record_duration=1,
                signal_class=EdfSignal,
                num_data_records=3,
                with_timestamps=True,
            ),
        ]
    )
    edf.append_signals(
        [
            EdfSignal(np.arange(3), 1, label="S4"),
            EdfSignal(np.arange(3), 1, label="S5"),
        ]
    )
    annsig_label = f"{edf._fmt} Annotations"
    expected = ["S1", "S2", annsig_label, "S3", "S4", "S5", annsig_label]
    assert [s.label for s in edf._signals] == expected


@pytest.mark.parametrize(
    ("length", "sampling_frequency"),
    [(1001, 10), (999, 10), (1000, 10.001), (1, 0.011)],
)
def test_append_signals_raises_error_on_duration_mismatch(
    length: int,
    sampling_frequency: float,
):
    edf = Edf([EdfSignal(np.arange(1000), 10)])
    with pytest.raises(ValueError, match="Inconsistent signal durations"):
        edf.append_signals(EdfSignal(np.arange(length), sampling_frequency))


@pytest.mark.parametrize(
    ("length", "sampling_frequency"),
    [(10, 0.5), (60, 3), (22, 1.1), (220, 11)],
)
def test_append_signals_raises_error_for_signals_incompatible_with_the_data_record_duration(
    length: int,
    sampling_frequency: float,
):
    edf = Edf([EdfSignal(np.arange(100), 5)], data_record_duration=0.2)
    with pytest.raises(ValueError, match="Not all signal lengths can be split"):
        edf.append_signals([EdfSignal(np.arange(length), sampling_frequency)])


def test_record_duration_with_repeated_fractional_rates():
    rates = (4, 0.5, 0.5, 1 / 3, 1 / 3)
    edf = Edf([EdfSignal(np.arange(round(12 * rate)), rate) for rate in rates])
    assert edf.data_record_duration == 6
    assert read_edf(edf.to_bytes()).num_data_records == 2


def test_update_data_record_duration():
    edf = Edf([EdfSignal(np.arange(100), 10)])
    edf.update_data_record_duration(0.1)
    assert edf.data_record_duration == 0.1
    assert edf.num_data_records == 100


def test_update_data_record_duration_method_pad_with_zero():
    edf = Edf(
        [EdfSignal(np.arange(100), 10, physical_range=(0, 99), digital_range=(-50, 49))]
    )
    edf.update_data_record_duration(0.3, method="pad")
    assert edf.data_record_duration == 0.3
    assert edf.num_data_records == 34
    assert edf.duration == 10.2
    np.testing.assert_array_equal(
        edf.signals[0].data,
        np.concatenate(
            [
                np.arange(100),
                np.zeros(2),
            ]
        ),
    )


@pytest.mark.parametrize("physical_range", [(5, 104), (-105, -6)])
def test_update_data_record_duration_method_pad_with_physical_minimum(
    physical_range: _FloatRange,
):
    test_data = np.arange(physical_range[0], physical_range[1] + 1)
    edf = Edf(
        [
            EdfSignal(
                test_data, 10, physical_range=physical_range, digital_range=(-50, 49)
            )
        ]
    )
    edf.update_data_record_duration(0.3, method="pad")
    assert edf.data_record_duration == 0.3
    assert edf.num_data_records == 34
    assert edf.duration == 10.2
    np.testing.assert_array_equal(
        edf.signals[0].data,
        np.concatenate(
            [
                test_data,
                np.ones(2) * physical_range[0],
            ]
        ),
    )


def test_update_data_record_duration_method_truncate():
    edf = Edf(
        [EdfSignal(np.arange(100), 10, physical_range=(0, 99), digital_range=(0, 99))]
    )
    edf.update_data_record_duration(0.3, method="truncate")
    assert edf.data_record_duration == 0.3
    assert edf.num_data_records == 33
    assert edf.duration == 9.9
    np.testing.assert_array_equal(
        edf.signals[0].data,
        np.arange(0, 99),
    )


def test_update_data_record_duration_raises_error_if_signal_duration_is_not_exactly_divisible():
    edf = Edf([EdfSignal(np.arange(100), 10)])
    with pytest.raises(
        ValueError,
        match="Signal duration of 10.0s is not exactly divisible by data_record_duration of 0.3s",
    ):
        edf.update_data_record_duration(0.3)


def test_update_data_record_duration_raises_error_if_sampling_rate_incompatible():
    edf = Edf([EdfSignal(np.arange(100), 10), EdfSignal(np.arange(100), 10)])
    with pytest.raises(
        ValueError,
        match="Cannot set data record duration to 0.05: Incompatible sampling frequency 10.* Hz",
    ):
        edf.update_data_record_duration(0.05)


@pytest.mark.parametrize("record_duration", [0, -1])
def test_update_data_record_duration_raises_error_if_data_record_duration_not_positive(
    record_duration: float,
):
    edf = Edf([EdfSignal(np.arange(100), 10)])
    with pytest.raises(ValueError, match="Data record duration must be positive"):
        edf.update_data_record_duration(record_duration)


def test_update_data_record_duration_with_annotations(tmp_file: Path):
    expected_data = np.arange(30)
    expected_annotations = (
        EdfAnnotation(0, None, "ann 1"),
        EdfAnnotation(10, None, "ann 2"),
        EdfAnnotation(20, None, "ann 3"),
    )
    edf = Edf(
        [EdfSignal(expected_data, 10, physical_range=(0, 29), digital_range=(0, 29))],
        annotations=expected_annotations,
    )
    edf.update_data_record_duration(0.3)
    edf.write(tmp_file)
    edf = read_edf(tmp_file)
    assert edf.data_record_duration == 0.3
    assert edf.num_data_records == 10
    np.testing.assert_array_equal(edf.signals[0].data, expected_data)
    assert edf.annotations == expected_annotations


def test_update_data_record_duration_with_multiple_annotations_signals(tmp_file: Path):
    expected_data = np.arange(30)
    expected_annotations1 = (
        EdfAnnotation(0, None, "ann 1"),
        EdfAnnotation(10, None, "ann 2"),
    )
    expected_annotations2 = (EdfAnnotation(20, None, "ann 3"),)
    edf = Edf(
        [
            EdfSignal(expected_data, 10, physical_range=(0, 29), digital_range=(0, 29)),
            _create_annotations_signal(
                expected_annotations1,
                data_record_duration=1,
                signal_class=EdfSignal,
                num_data_records=3,
                with_timestamps=True,
            ),
            _create_annotations_signal(
                expected_annotations2,
                data_record_duration=1,
                signal_class=EdfSignal,
                num_data_records=3,
                with_timestamps=False,
            ),
        ],
        data_record_duration=1,
    )
    edf.update_data_record_duration(0.3)
    edf.write(tmp_file)
    edf = read_edf(tmp_file)
    assert edf.data_record_duration == 0.3
    assert edf.num_data_records == 10
    np.testing.assert_array_equal(edf.signals[0].data, expected_data)
    assert edf.annotations == expected_annotations1 + expected_annotations2


def test_update_data_record_duration_annotations_only_raises_error_if_data_record_duration_not_zero():
    edf = Edf(
        [],
        annotations=(EdfAnnotation(0, None, "ann 1"),),
    )
    with pytest.raises(ValueError, match="Data record duration must be zero"):
        edf.update_data_record_duration(0.3)


def test_update_data_record_duration_annotations_only(tmp_file: Path):
    edf = Edf(
        [],
        annotations=(EdfAnnotation(0, None, "ann 1"),),
    )
    edf.update_data_record_duration(0.0)
    edf.write(tmp_file)
    edf = read_edf(tmp_file)
    assert edf.data_record_duration == 0.0
    assert edf.num_data_records == 1


@pytest.mark.parametrize(
    ("method", "expected_num_records"), [("pad", 14), ("truncate", 13)]
)
def test_update_data_record_duration_pad_or_truncate_with_annotations(
    method: Literal["pad", "truncate"], expected_num_records: int, tmp_file: Path
):
    expected_data = np.arange(40)
    expected_annotations = (
        EdfAnnotation(0, 5, "ann 1"),
        EdfAnnotation(10, 4, "ann 2"),
        EdfAnnotation(20, 10, "ann 3"),
    )
    edf = Edf(
        [EdfSignal(expected_data, 10, physical_range=(0, 39), digital_range=(0, 39))],
        annotations=expected_annotations,
    )
    edf.update_data_record_duration(0.3, method=method)
    edf.write(tmp_file)
    edf = read_edf(tmp_file)
    assert edf.data_record_duration == 0.3
    assert edf.num_data_records == expected_num_records
    assert edf.duration == expected_num_records * 0.3
    assert edf.annotations == expected_annotations


def test_update_data_record_duration_with_subsecond_offset(tmp_file: Path):
    expected_annotations = (EdfAnnotation(5, 5, "ann 1"),)
    microseconds_offset = 153781
    edf = Edf(
        [EdfSignal(np.arange(100), 10, physical_range=(0, 99), digital_range=(0, 99))],
        annotations=expected_annotations,
        starttime=datetime.time(0, 0, 0, microseconds_offset),
    )
    edf.update_data_record_duration(2.5)
    edf.write(tmp_file)
    edf = read_edf(tmp_file)
    assert edf.data_record_duration == 2.5
    assert edf.num_data_records == 4
    assert edf.duration == 10
    assert edf.annotations == expected_annotations
    assert edf.starttime.microsecond == microseconds_offset


def test_sampling_frequencies_leading_to_floating_point_issues_in_signal_duration_calculation(
    tmp_file: Path,
):
    Edf(
        signals=[EdfSignal(np.arange(220), 22 / 9), EdfSignal(np.arange(90), 1)],
        data_record_duration=9,
    ).write(tmp_file)
    edf = read_edf(tmp_file)
    assert edf.num_data_records == 10
    assert edf.signals[0].samples_per_data_record == 22
    assert edf.signals[1].samples_per_data_record == 9


# fmt: off
@pytest.mark.parametrize(
    ("extra_bytes", "num_records_in_header", "expected_warning"),
    [
    #    extra bytes     num records field    expected warning
        (0,              10,                  None),
        (1,              10,                  "Incomplete data record at the end of the [BE]DF file"),
        (13,             10,                  "Incomplete data record at the end of the [BE]DF file"),
        (0,              9,                   "[BE]DF header indicates 9 data records, but file contains 10 records. Updating header."),
        (0,              11,                  "[BE]DF header indicates 11 data records, but file contains 10 records. Updating header."),
        (0,              -1,                  "[BE]DF header indicates -1 data records, but file contains 10 records. Updating header."),
    ],
)
def test_read_edf_with_invalid_number_of_records(
    tmp_file: Path,
    extra_bytes: int,
    num_records_in_header: int,
    expected_warning: str,
):
    read_edf(EDF_FILE).write(tmp_file)
    with tmp_file.open("rb+") as file:
        file.seek(236)
        file.write(f"{num_records_in_header: <8}".encode("ascii"))
        if extra_bytes > 0:
            file.seek(0, 2)
            file.write(b"\0" * extra_bytes)

    for io_obj in (
        tmp_file,
        tmp_file.read_bytes(),
        io.BytesIO(tmp_file.read_bytes()),
    ):
        if expected_warning is None:
            ctx = nullcontext()
        else:
            ctx = pytest.warns(UserWarning, match=expected_warning)
        with ctx:
            edf = read_edf(io_obj)
        assert edf.num_data_records == 10
        comparison_edf = read_edf(EDF_FILE)
        for signal, comparison_signal in zip(edf.signals, comparison_edf.signals):
            np.testing.assert_array_equal(signal.data, comparison_signal.data)
# fmt: on


@pytest.mark.bdf
def test_fail_lazy_load_bdf():
    from edfio.edf import _read_file

    bdf_data = EDF_FILE.read_bytes()
    with pytest.raises(
        ValueError,
        match="Lazy loading is only supported for local file paths and bytes-like objects",
    ):
        _read_file(bdf_data, lazy_load_data=True, header_encoding="ascii", class_=Bdf)


@pytest.mark.edf
@pytest.mark.parametrize("wrap", [bytes, bytearray, memoryview])
def test_lazy_load_bytes_like(wrap):
    edf_data = wrap(EDF_FILE.read_bytes())
    edf = read_edf(edf_data, lazy_load_data=True)
    assert len(edf.signals) > 0
    for signal in edf.signals:
        assert signal._digital is None
        assert signal._lazy_loader is not None
    comparison_edf = read_edf(EDF_FILE)
    for signal, comparison_signal in zip(edf.signals, comparison_edf.signals):
        np.testing.assert_array_equal(signal.data, comparison_signal.data)


@pytest.mark.edf
def test_starttime_keeps_annotations_lazy():
    edf = read_edf(memoryview(SUBSECOND_TEST_FILE.read_bytes()))
    assert edf.starttime == datetime.time(4, 5, 56, 394531)
    assert edf._timekeeping_signal._digital is None


@pytest.mark.edf
def test_lazy_write(tmp_file):
    raw = SUBSECOND_TEST_FILE.read_bytes()
    edf = read_edf(raw)
    assert edf.to_bytes() == raw
    edf.write(tmp_file)
    assert all(s._digital is None for s in edf._signals)
    assert tmp_file.read_bytes() == raw
    read_edf(tmp_file).write(tmp_file)
    assert tmp_file.read_bytes() == raw


@pytest.mark.edf
def test_lazy_write_after_changes():
    raw = Edf(
        [EdfSignal(np.arange(4) + i, 1, physical_range=(0, 5)) for i in range(2)]
    ).to_bytes()
    edf = read_edf(raw)
    edf.signals[1].digital[0] = 42
    assert read_edf(edf.to_bytes()).signals[1].digital[0] == 42
    reversed_edf = Edf(read_edf(raw).signals[::-1])
    np.testing.assert_array_equal(
        read_edf(reversed_edf.to_bytes()).signals[0].digital,
        read_edf(raw).signals[1].digital,
    )


@pytest.mark.edf
def test_lazy_loader_released_after_updates():
    edf = read_edf(EDF_FILE)
    signal = edf.signals[0]
    signal.update_data(signal.get_data_slice(0, edf.duration))
    assert signal._lazy_loader is None
    edf.slice_between_seconds(0, 30)
    assert all(s._lazy_loader is None for s in edf.signals)


@pytest.mark.edf
def test_lazy_load_bytes_is_zero_copy():
    # The lazy-loader's numpy buffer must share memory with the user-provided
    # bytes — no intermediate copy anywhere in the read path.
    raw = EDF_FILE.read_bytes()
    edf = read_edf(raw, lazy_load_data=True)
    loader_buffer = edf.signals[0]._lazy_loader.buffer
    tail = np.frombuffer(raw, dtype=np.uint8)[edf.bytes_in_header_record :]
    assert np.shares_memory(loader_buffer, tail)


@pytest.mark.edf
def test_fail_lazy_load_bytesio():
    with pytest.raises(
        ValueError,
        match="Lazy loading is only supported for local file paths and bytes-like objects",
    ):
        read_edf(io.BytesIO(EDF_FILE.read_bytes()), lazy_load_data=True)


@pytest.mark.edf
def test_fail_lazy_load_buffered_reader(tmp_path):
    file = tmp_path / "stream.edf"
    file.write_bytes(EDF_FILE.read_bytes())
    with file.open("rb") as stream:
        with pytest.raises(
            ValueError,
            match="Lazy loading is only supported for local file paths and bytes-like objects",
        ):
            read_edf(stream, lazy_load_data=True)


@pytest.mark.edf
def test_lazy_loading_auto_enabled_for_bytes():
    edf = read_edf(EDF_FILE.read_bytes())
    assert len(edf.signals) > 0
    for signal in edf.signals:
        assert signal._digital is None
        assert signal._lazy_loader is not None


def test_lazy_loading_auto_disabled_for_streams():
    edf = read_edf(io.BytesIO(EDF_FILE.read_bytes()))
    assert len(edf.signals) > 0
    for signal in edf.signals:
        assert signal._digital is not None
        assert signal._lazy_loader is None


@pytest.mark.edf
def test_lazy_loading_defaults_to_true_for_paths():
    edf = read_edf(EDF_FILE)
    assert len(edf.signals) > 0
    for signal in edf.signals:
        assert signal._digital is None
        assert signal._lazy_loader is not None


@pytest.mark.timeout(10)
def test_create_edf_with_many_annotations():
    duration = 8 * 3600
    signals = [EdfSignal(np.zeros(duration * 10), 10)]
    annotations = [EdfAnnotation(second + 0.5, None, "A") for second in range(duration)]
    edf = Edf(signals, annotations=annotations)
    assert edf is not None


@pytest.mark.parametrize("edf_klass", [Edf, Bdf])
@pytest.mark.parametrize("signal_klass", [EdfSignal, BdfSignal])
def test_edf_bdf_cross_error(edf_klass, signal_klass):
    signal = signal_klass(np.arange(10), 1)
    if edf_klass._signal_class is type(signal):
        ctx = nullcontext()
    else:
        ctx = pytest.raises(ValueError, match="Signal 0 .* has format .* but .*")
    with ctx:
        edf_klass([signal])


def test_read_edf_with_latin_1_encoded_header_fields(tmp_file: Path):
    signal = EdfSignal(np.arange(10), 1)
    signal._label = "Posição".encode("latin-1").ljust(16)
    signal._transducer_type = "Cânula".encode("latin-1").ljust(80)
    signal._physical_dimension = "µV".encode("latin-1").ljust(8)
    signal._prefiltering = "é".encode("latin-1").ljust(80)

    edf = Edf([signal])
    edf._local_patient_identification = "X X X René".encode("latin-1").ljust(80)
    edf._local_recording_identification = "Startdate X X Soméone X".encode(
        "latin-1"
    ).ljust(80)
    assert edf.num_data_records == 10
    edf.write(tmp_file)

    edf = read_edf(tmp_file)
    assert edf.signals[0].samples_per_data_record == 1
    assert edf.num_data_records == 10
    assert edf.signals[0].label == "Posi��o"
    assert edf.signals[0].transducer_type == "C�nula"
    assert edf.signals[0].physical_dimension == "�V"
    assert edf.signals[0].prefiltering == "�"
    assert edf.patient.name == "Ren�"
    assert edf.recording.investigator_technician_code == "Som�one"

    edf = read_edf(tmp_file, header_encoding="latin-1")
    assert edf.signals[0].label == "Posição"
    assert edf.signals[0].transducer_type == "Cânula"
    assert edf.signals[0].physical_dimension == "µV"
    assert edf.signals[0].prefiltering == "é"
    assert edf.patient.name == "René"
    assert edf.recording.investigator_technician_code == "Soméone"


# Using Edf or EdfSignal in pytest.mark.parametrize breaks our mechanism to
# automatically test both EDF and BDF. These tests ensure such cases are detected.
@pytest.mark.xfail(strict=True)
@pytest.mark.parametrize("edf", [Edf([EdfSignal(np.arange(10), 1)])])
def test_parametrization_check_edf(edf):
    pass  # pragma: no cover


@pytest.mark.xfail(strict=True)
@pytest.mark.parametrize("signal", [EdfSignal(np.arange(10), 1)])
def test_parametrization_check_edf_signal(signal):
    pass  # pragma: no cover
