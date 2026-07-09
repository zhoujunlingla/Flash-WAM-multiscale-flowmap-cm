import math

from consistency import cm_scales, end_ids_from_ratio


ORIGIN = 1_000


class Ids(tuple):
    def __add__(self, stride):
        return Ids(value + stride for value in self)

    def clamp(self, *, max):
        return Ids(min(value, max) for value in self)


def scales_at(step):
    return cm_scales(True, step, ORIGIN, 0.25, 0.1, 500)


def short_weight_at(step):
    scales = scales_at(step)
    return scales[1][2] if len(scales) == 2 else 0.0


def test_resume_relative_warmup():
    assert math.isclose(short_weight_at(ORIGIN), 0.0)
    assert math.isclose(short_weight_at(ORIGIN + 250), 0.05)
    assert math.isclose(short_weight_at(ORIGIN + 500), 0.1)


def test_zero_ramp_only_builds_official_ratio1():
    assert scales_at(ORIGIN) == [("official", 1.0, 1.0)]


def test_ratio1_endpoint_matches_official():
    start_ids = Ids((0, 499, 750, 999))
    actual = end_ids_from_ratio(start_ids, 500, 1.0, 999)
    official = Ids((500, 999, 999, 999))
    assert actual == official


if __name__ == "__main__":
    test_resume_relative_warmup()
    test_zero_ramp_only_builds_official_ratio1()
    test_ratio1_endpoint_matches_official()
    print("multiscale consistency checks passed")
