from __future__ import annotations

import decimal
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, NamedTuple, TypeVar, Union

import numpy as np
import numpy.typing as npt

from edfio.edf_signal import BdfSignal, EdfSignal

_ANNOTATIONS_PATTERN = re.compile(
    """
    ([+-]\\d+(?:\\.?\\d+)?)       # onset
    (?:\x15(\\d+(?:\\.?\\d+)?))?  # duration, optional
    (?:\x14(.*?))                 # annotation texts
    \x14\x00                      # terminator
    """,
    re.VERBOSE,
)


def _encode_annotation_onset(onset: float) -> str:
    # Use the shortest decimal string that round-trips to the same float, in
    # positional (non-scientific) notation as required by EDF+. A fixed-precision
    # format such as f"{onset:+.12f}" exposes binary rounding noise once the
    # integer part is large (e.g. 8192.202312 -> "+8192.202311999999"), producing
    # an onset that drifts from the intended sub-second offset and is rejected by
    # strict EDF+ readers.
    return np.format_float_positional(onset, unique=True, trim="-", sign=True)


def _encode_annotation_duration(duration: float) -> str:
    if duration < 0:
        raise ValueError(f"Annotation duration must be positive, is {duration}")
    return np.format_float_positional(duration, unique=True, trim="-")


class EdfAnnotation(NamedTuple):
    """A single EDF+ annotation.

    Parameters
    ----------
    onset : float
        The annotation onset in seconds from recording start.
    duration : float | None
        The annotation duration in seconds (`None` if annotation has no duration).
    text : str
        The annotation text, can be empty.
    """

    onset: float
    duration: float | None
    text: str

    def __lt__(self, other: Any) -> bool:
        if not isinstance(other, EdfAnnotation):
            return NotImplemented  # pragma: no cover
        return (
            self.onset,
            -1 if self.duration is None else self.duration,
            self.text,
        ) < (
            other.onset,
            -1 if other.duration is None else other.duration,
            other.text,
        )


_Signal = TypeVar("_Signal", bound=Union[EdfSignal, BdfSignal])


def _create_annotations_signal(
    annotations: Iterable[EdfAnnotation],
    *,
    num_data_records: int,
    data_record_duration: float,
    signal_class: type[_Signal],
    with_timestamps: bool = True,
    subsecond_offset: float = 0,
) -> _Signal:
    data_record_starts = np.arange(num_data_records) * data_record_duration
    # list.pop() is O(1) and list.pop(0) is O(n), so using a reversed list is faster
    annotations = sorted(annotations, reverse=True)
    data_records = []
    for i, start in enumerate(data_record_starts):
        end = start + data_record_duration
        tals: list[_EdfTAL] = []
        record = b""
        if with_timestamps:
            record = (
                _encode_annotation_onset(start + subsecond_offset).encode()
                + b"\x14\x14\x00"
            )
        while annotations and (
            annotations[-1].onset < end or i == num_data_records - 1
        ):
            ann = annotations.pop()
            tals.append(
                _EdfTAL(
                    ann.onset + subsecond_offset,
                    ann.duration,
                    [ann.text],
                )
            )
        if tals or not with_timestamps:
            record += _EdfAnnotationsDataRecord(tals).to_bytes()
        data_records.append(record)
    return _data_records_to_annotations_signal(
        data_records, signal_class, data_record_duration
    )


def _pack_annotation_records(
    data_records: list[bytes], bytes_per_sample: int
) -> tuple[int, npt.NDArray[np.uint8]]:
    maxlen = max(map(len, data_records))
    maxlen = math.ceil(maxlen / bytes_per_sample) * bytes_per_sample
    return maxlen, np.asarray(data_records, dtype=f"S{maxlen}").view(np.uint8)


def _data_records_to_annotations_signal(
    data_records: list[bytes],
    signal_class: type[_Signal],
    data_record_duration: float,
) -> _Signal:
    bytes_per_sample = signal_class._bytes_per_sample
    maxlen, raw = _pack_annotation_records(data_records, bytes_per_sample)
    divisor = data_record_duration if data_record_duration else 1
    signal = signal_class(
        np.arange(1.0),  # placeholder signal, as argument `data` is non-optional
        sampling_frequency=maxlen // bytes_per_sample / divisor,
        physical_range=signal_class._default_digital_range,
    )
    signal._label = f"{signal_class._fmt} Annotations ".encode()
    signal._set_samples_per_data_record(maxlen // bytes_per_sample)
    signal._digital = raw  # type: ignore[assignment]
    return signal  # type: ignore[return-value]


@dataclass
class _EdfTAL:
    onset: float
    duration: float | None
    texts: list[str]

    def to_bytes(self) -> bytes:
        timing = _encode_annotation_onset(self.onset)
        if self.duration is not None:
            timing += f"\x15{_encode_annotation_duration(self.duration)}"
        texts_joined = "\x14".join(self.texts)
        return f"{timing}\x14{texts_joined}\x14".encode()


def _parse_tals(raw: bytes) -> list[tuple[str, str, str]]:
    matches: list[tuple[str, str, str]] = _ANNOTATIONS_PATTERN.findall(raw.decode())
    if not matches and raw.replace(b"\x00", b""):
        raise ValueError(f"No valid annotations found in {raw!r}")
    return matches


@dataclass
class _EdfAnnotationsDataRecord:
    tals: list[_EdfTAL]

    def to_bytes(self) -> bytes:
        return b"\x00".join(tal.to_bytes() for tal in self.tals) + b"\x00"

    @classmethod
    def from_bytes(cls, raw: bytes) -> _EdfAnnotationsDataRecord:
        tals: list[_EdfTAL] = []
        for onset, duration, texts in _parse_tals(raw):
            tals.append(
                _EdfTAL(
                    float(onset),
                    float(duration) if duration else None,
                    list(texts.split("\x14")),
                )
            )
        return cls(tals)

    @property
    def annotations(self) -> list[EdfAnnotation]:
        return [
            EdfAnnotation(tal.onset, tal.duration, text)
            for tal in self.tals
            for text in tal.texts
        ]

    def drop_annotations_with_text(self, text: str) -> None:
        for tal in self.tals:
            while text in tal.texts:
                tal.texts.remove(text)
        self.tals = [tal for tal in self.tals if tal.texts]


def _get_data_record_onset(data_record: npt.NDArray[np.uint8]) -> decimal.Decimal:
    raw = data_record.tobytes()
    match = _ANNOTATIONS_PATTERN.search(raw.decode())
    if not match:
        raise ValueError(f"No valid annotations found in {raw!r}")
    return decimal.Decimal(match[1])
