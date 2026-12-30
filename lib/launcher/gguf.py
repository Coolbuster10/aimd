"""Reads the header of a GGUF file. The file is untrusted: every length and count is checked."""
import mmap
import os
import re
import struct

MAX_KEYS = 1 << 16
MAX_TENSORS = 1 << 20
MAX_STRING = 1 << 26  # chat templates are long; nothing real comes near 64 MiB
MAX_DIMENSIONS = 4

SHARD = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$")

STRING, ARRAY = 8, 9
SCALARS = {
    0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d",
}
TENSOR_TYPES = dict(enumerate(
    "F32 F16 Q4_0 Q4_1 ? ? Q5_0 Q5_1 Q8_0 Q8_1 Q2_K Q3_K Q4_K Q5_K Q6_K Q8_K IQ2_XXS IQ2_XS IQ3_XXS IQ1_S "
    "IQ4_NL IQ3_S IQ2_S IQ4_XS I8 I16 I32 I64 F64 IQ1_M BF16 ? ? ? TQ1_0 TQ2_0 ? ? ? MXFP4 NVFP4 Q1_0 Q2_0 "
    "F8_E4M3".split()
))


class BadModel(ValueError):
    """The file is not a GGUF this reader accepts."""


def shards(path):
    """Every file of a split model, or just the file."""
    match = SHARD.search(path)
    if not match:
        return [path]
    total = int(match[2])
    return [f"{path[:match.start()]}-{n:05}-of-{total:05}.gguf" for n in range(1, total + 1)]


def difference(metadata, architecture, wanted):
    """The first setting that is not as wanted, as text, or None. Every number must be there, and no other."""
    prefix = architecture + "."
    found = {k[len(prefix):]: v for k, v in metadata.items() if k.startswith(prefix) and k != prefix + "context_length"}
    for name in sorted(wanted.keys() | found.keys()):
        want, have = wanted.get(name), found.get(name)
        same = have == want if isinstance(want, str) else isinstance(have, (int, float)) and want is not None and abs(have - want) <= abs(want) * 1e-6
        if not same:
            return f"{name} is {have}, not {want}"
    return None


class Header:
    """metadata: every value except arrays, which are skipped. types: {tensor type name: count}. kinds: {tensor: its type}."""

    def __init__(self, path, tensors=True):
        self.metadata = {}
        self.types = {}
        self.kinds = {}
        self._offsets = {}
        try:
            with open(path, "rb") as file:
                self._size = os.fstat(file.fileno()).st_size
                if self._size < 24:
                    raise BadModel("too short to be a GGUF file")
                with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as self._data:
                    self._read(tensors)
        except (struct.error, UnicodeDecodeError) as error:
            raise BadModel(f"damaged header: {error}") from None

    def _read(self, tensors):
        if self._data[:4] != b"GGUF":
            raise BadModel("not a GGUF file")
        self._at = 4
        version = self._number("<I")
        if version not in (2, 3):
            raise BadModel(f"GGUF version {version} is not supported")
        self.tensor_count = self._count(MAX_TENSORS, "tensors")
        for _ in range(self._count(MAX_KEYS, "metadata keys")):
            key = self._string()
            value = self._value(self._number("<I"))
            if value is not None:
                self.metadata[key] = value
        if tensors:
            for _ in range(self.tensor_count):
                self._tensor()

    def names(self):
        """Every tensor in the file."""
        return self._offsets.keys()

    def start(self, name):
        """Where this tensor begins in the file."""
        padding = -self._at % self.metadata.get("general.alignment", 32)
        return self._at + padding + self._offsets[name]

    def tensor_size(self, name):
        """Bytes from this tensor to the next one, or to the end of the file. 0 if the tensor is not here."""
        if name not in self._offsets:
            return 0
        start = self._offsets[name]
        return min((o for o in self._offsets.values() if o > start), default=max(self._size - self._at, start)) - start

    def _tensor(self):
        tensor = self._string()
        dimensions = self._number("<I")
        if dimensions > MAX_DIMENSIONS:
            raise BadModel(f"a tensor has {dimensions} dimensions")
        self._skip(8 * dimensions)
        kind = self._number("<I")
        name = TENSOR_TYPES.get(kind, "?")
        name = f"type {kind}" if name == "?" else name
        self.types[name] = self.types.get(name, 0) + 1
        self.kinds[tensor] = name
        self._offsets[tensor] = self._number("<Q")

    def _value(self, kind):
        if kind == STRING:
            return self._string()
        if kind != ARRAY:
            return self._number(self._scalar(kind))
        item = self._number("<I")
        count = self._number("<Q")
        if item == STRING:
            if count > self._size // 8:
                raise BadModel("an array is longer than the file")
            for _ in range(count):
                self._skip_string()
        else:
            self._skip(struct.calcsize(self._scalar(item)) * count)
        return None

    @staticmethod
    def _scalar(kind):
        if kind not in SCALARS:
            raise BadModel(f"unknown value type {kind}")
        return SCALARS[kind]

    def _number(self, form):
        start = self._at
        self._skip(struct.calcsize(form))
        return struct.unpack_from(form, self._data, start)[0]

    def _count(self, limit, what):
        count = self._number("<Q")
        if count > limit:
            raise BadModel(f"{count} {what} is too many")
        return count

    def _string(self):
        start = self._skip_string()
        return self._data[start:self._at].decode("utf-8")

    def _skip_string(self):
        length = self._number("<Q")
        if length > MAX_STRING:
            raise BadModel("a string is too long")
        start = self._at
        self._skip(length)
        return start

    def _skip(self, length):
        if length > self._size - self._at:
            raise BadModel("the file ends inside its header")
        self._at += length
