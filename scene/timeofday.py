"""The clock: what hour it is, how fast it runs, and the weather switches.

Time is an ordinary float hour, so the sun moves continuously. T multiplies
the rate (1x, 2x, 4x, 6x, 8x, back to 1x) so a whole day can be shown without
anyone standing around waiting for night.

Weather is two independent amounts that fade in and out. Snow and rain are
mutually exclusive, and 0 clears both.
"""

from dataclasses import dataclass

import glfw

from scene.atmosphere import atmosphere_at, with_weather

SECONDS_PER_DAY = 360.0      # at 1x; 8x squeezes a whole day into 45 seconds
SPEEDS = (1, 2, 4, 6, 8)
START_HOUR = 15.0
WEATHER_SECONDS = 3.0

TIME_KEYS = {
    glfw.KEY_5: 9.0,         # morning
    glfw.KEY_6: 15.0,        # afternoon
    glfw.KEY_7: 17.6,        # sunset over the sea
    glfw.KEY_8: 23.0,        # night
}
SPEED_KEY = glfw.KEY_T
SNOW_KEY = glfw.KEY_1
RAIN_KEY = glfw.KEY_2
CLEAR_KEY = glfw.KEY_0

SNOW_ACCUM_SECONDS = 28.0   # reach full cover while snowing
SNOW_MELT_SECONDS = 45.0    # slowly melt once snow stops
RAIN_ACCUM_SECONDS = 18.0   # reach full puddles while raining
RAIN_DRY_SECONDS = 30.0     # slowly dry once rain stops


@dataclass
class SkyClock:
    hour: float
    speed_index: int
    snow: float              # 0..1 settled snow right now
    snow_target: float
    rain: float              # 0..1 rain right now
    rain_target: float
    snow_cover: float        # 0..1 accumulated snow on surfaces
    rain_accum: float        # 0..1 accumulated puddles
    keys_down: dict          # edge detection for the hotkeys


def create_clock():
    return SkyClock(hour=START_HOUR, speed_index=0,
                    snow=0.0, snow_target=0.0,
                    rain=0.0, rain_target=0.0,
                    snow_cover=0.0, rain_accum=0.0,
                    keys_down={})


def update_clock(clock, window, delta):
    listen_for_clock_keys(clock, window)
    advance_time(clock, delta)
    advance_weather(clock, delta)


def listen_for_clock_keys(clock, window):
    """Hotkeys fire once per press, not once per frame."""
    for key, hour in TIME_KEYS.items():
        if pressed_once(clock, window, key):
            jump_to_hour(clock, hour)

    if pressed_once(clock, window, SPEED_KEY):
        cycle_speed(clock)

    if pressed_once(clock, window, SNOW_KEY):
        toggle_snow(clock)

    if pressed_once(clock, window, RAIN_KEY):
        toggle_rain(clock)

    if pressed_once(clock, window, CLEAR_KEY):
        clear_weather(clock)


def pressed_once(clock, window, key):
    down = glfw.get_key(window, key) == glfw.PRESS
    was_down = clock.keys_down.get(key, False)
    clock.keys_down[key] = down
    return down and not was_down


def advance_time(clock, delta):
    clock.hour = (clock.hour + delta * 24.0 / SECONDS_PER_DAY * speed(clock)) % 24.0


def advance_weather(clock, delta):
    step = delta / WEATHER_SECONDS
    clock.snow = approach(clock.snow, clock.snow_target, step)
    clock.rain = approach(clock.rain, clock.rain_target, step)

    # Accumulation is slower than particle fade; snow melts, rain dries.
    if clock.snow_target > 0.5:
        clock.snow_cover = min(1.0, clock.snow_cover + delta / SNOW_ACCUM_SECONDS)
    else:
        clock.snow_cover = max(0.0, clock.snow_cover - delta / SNOW_MELT_SECONDS)

    if clock.rain_target > 0.5:
        clock.rain_accum = min(1.0, clock.rain_accum + delta / RAIN_ACCUM_SECONDS)
    else:
        clock.rain_accum = max(0.0, clock.rain_accum - delta / RAIN_DRY_SECONDS)


def approach(value, target, step):
    if value < target:
        return min(target, value + step)
    return max(target, value - step)


def speed(clock):
    return SPEEDS[clock.speed_index]


def cycle_speed(clock):
    clock.speed_index = (clock.speed_index + 1) % len(SPEEDS)
    print(f"time speed: {speed(clock)}x")


def jump_to_hour(clock, hour):
    clock.hour = hour % 24.0
    print(f"time: {clock_caption(clock)}")


def toggle_snow(clock):
    """Snow on or off; rain is switched off in the same press."""
    if clock.snow_target > 0.5:
        clock.snow_target = 0.0
        print("weather: clear")
    else:
        clock.snow_target = 1.0
        clock.rain_target = 0.0
        print("weather: snow")


def toggle_rain(clock):
    """Rain on or off; snow is switched off in the same press."""
    if clock.rain_target > 0.5:
        clock.rain_target = 0.0
        print("weather: clear")
    else:
        clock.rain_target = 1.0
        clock.snow_target = 0.0
        print("weather: rain")


def clear_weather(clock):
    clock.snow_target = 0.0
    clock.rain_target = 0.0
    print("weather: clear")


def current_atmosphere(clock):
    return with_weather(atmosphere_at(clock.hour), clock.snow, clock.rain,
                        snow_cover=clock.snow_cover,
                        rain_accum=clock.rain_accum)


def clock_caption(clock):
    """The bottom-left caption: 24-hour clock and current speed."""
    total_minutes = int(clock.hour * 60.0) % (24 * 60)
    hours, minutes = divmod(total_minutes, 60)
    return f"{hours:02d}:{minutes:02d}  {speed(clock)}x"
