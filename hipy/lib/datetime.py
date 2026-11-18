"""datetime.date and datetime.timedelta, the parts compiled: a date argument (DuckDB's DATE) held
as its days since 1970-01-01 (ir.date), date - date as a timedelta of whole days, .days,
comparisons, truthiness, str() (isoformat), and both converted back to Python's own objects."""
__HIPY_MODULE__ = "datetime"

import sys

import hipy
import hipy.intrinsics as intrinsics
import hipy.ir as ir
from hipy.value import SimpleType, Type, Value, ValueHolder, static_object

hipy.register(sys.modules[__name__])


@hipy.classdef
class date(Value):
    __HIPY_MUTABLE__ = False
    __HIPY_NESTED_OBJECTS__ = False

    def __init__(self, value):
        super().__init__(value)

    @staticmethod
    def __hipy_create_type__(*args) -> Type:
        return SimpleType(date, ir.date)

    def __hipy_get_type__(self):
        return SimpleType(date, ir.date)

    @hipy.compiled_function
    def __topython__(self):
        return intrinsics.call_builtin("scalar.date.to_python", object, [self])

    @hipy.compiled_function
    def _days(self):
        return intrinsics.call_builtin("scalar.date.days", int, [self])

    @hipy.compiled_function
    def __sub__(self, other):
        if intrinsics.isa(other, date):
            return timedelta(self._days() - other._days())
        else:
            intrinsics.not_implemented()

    @hipy.compiled_function
    def __eq__(self, other):
        if intrinsics.isa(other, date):
            return self._days() == other._days()
        return False

    @hipy.compiled_function
    def __ne__(self, other):
        if intrinsics.isa(other, date):
            return self._days() != other._days()
        return True

    @hipy.compiled_function
    def __lt__(self, other):
        if intrinsics.isa(other, date):
            return self._days() < other._days()
        intrinsics.not_implemented()

    @hipy.compiled_function
    def __le__(self, other):
        if intrinsics.isa(other, date):
            return self._days() <= other._days()
        intrinsics.not_implemented()

    @hipy.compiled_function
    def __gt__(self, other):
        if intrinsics.isa(other, date):
            return self._days() > other._days()
        intrinsics.not_implemented()

    @hipy.compiled_function
    def __ge__(self, other):
        if intrinsics.isa(other, date):
            return self._days() >= other._days()
        intrinsics.not_implemented()

    @hipy.compiled_function
    def __bool__(self):
        return True             # (every date is true)

    @hipy.compiled_function
    def __str__(self):
        return intrinsics.call_builtin("scalar.date.isoformat", str, [self])

    @hipy.compiled_function
    def isoformat(self):
        return intrinsics.call_builtin("scalar.date.isoformat", str, [self])

    @hipy.compiled_function
    def __hipy__repr__(self):
        return "datetime.date(" + intrinsics.call_builtin("scalar.date.repr_args", str, [self]) + ")"


@hipy.classdef
class timedelta(static_object[("days",)]):
    """A whole number of days (date - date): datetime.timedelta(days=...)."""
    def __init__(self, days):
        super().__init__(lambda args: timedelta(*args), days)

    @staticmethod
    @hipy.raw
    def __create__(days, _context=None):
        return ValueHolder(timedelta(days), _context)

    @hipy.compiled_function
    def __topython__(self):
        return intrinsics.import_pymodule("datetime").timedelta(self.days)

    @hipy.compiled_function
    def __bool__(self):
        return self.days != 0

    @hipy.compiled_function
    def __eq__(self, other):
        if intrinsics.isa(other, timedelta):
            return self.days == other.days
        return False

    @hipy.compiled_function
    def __lt__(self, other):
        if intrinsics.isa(other, timedelta):
            return self.days < other.days
        intrinsics.not_implemented()

    @hipy.compiled_function
    def __gt__(self, other):
        if intrinsics.isa(other, timedelta):
            return self.days > other.days
        intrinsics.not_implemented()
