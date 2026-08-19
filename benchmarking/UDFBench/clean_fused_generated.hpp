#pragma once
std::string val_494 = std::string(" ", 1);
std::string val_530 = std::string("", 0);
std::string val_550 = std::string(" ", 1);
std::string val_572 = std::string("[]", 2);

inline std::string clean_fused(std::string val_352);

inline std::tuple<std::string> try_fn1(std::string val_354);

inline std::tuple<>
loop_fn4(std::tuple<std::shared_ptr<std::vector<std::string>>> val_489,
         std::tuple<> val_490, std::string val_491);

inline std::tuple<>
loop_fn5(std::tuple<std::shared_ptr<std::vector<std::string>>> val_511,
         std::tuple<> val_512, std::string val_513);

inline bool bound_fn6(std::string val_524, std::string val_525);

inline std::tuple<std::string, bool>
loop_fn6(std::tuple<std::string> val_538, std::tuple<std::string, bool> val_539,
         std::string val_540);

inline bool bound_fn7(std::string val_563, std::string val_564);

inline std::tuple<std::string> except_fn1();

inline std::string clean_fused(std::string val_352) {
  uint8_t val_353 = 0;
  builtin::bound_fn<
      std::add_pointer<std::tuple<std::string>(std::string)>::type, std::string>
      val_574 = builtin::bound_fn(&try_fn1, val_352);
  std::add_pointer<std::tuple<std::string>()>::type val_575 = &except_fn1;

  std::tuple<std::string> val_576;
  try {
    val_576 = try_fn1(val_352);
  } catch (...) {
    val_576 = except_fn1();
  }

  std::string val_577 = std::get<0>(val_576);
  return val_577;
}

inline std::tuple<std::string> try_fn1(std::string val_354) {
  uint8_t val_355 = 0;
  std::shared_ptr<std::vector<std::string>> val_356 =
      builtin::json_loads_list_str(val_354);
  std::shared_ptr<std::vector<std::string>> val_422 =
      std::make_shared<std::vector<std::string>>();
  std::tuple<std::shared_ptr<std::vector<std::string>>> val_559 =
      std::make_tuple(val_422);
  std::tuple<> val_560 = std::make_tuple();
  std::add_pointer<std::tuple<>(
      std::tuple<std::shared_ptr<std::vector<std::string>>>, std::tuple<>,
      std::string)>::type val_561 = &loop_fn4;

  std::tuple<> val_562 = val_560;
  for (auto &v1 : *val_356) {
    val_562 = val_561(val_559, val_562, v1);
  }

  std::add_pointer<bool(std::string, std::string)>::type val_567 = &bound_fn7;
  std::sort(val_422->begin(), val_422->end(),
            [&](auto left, auto right) { return bound_fn7(left, right); });
  std::string val_569 = builtin::json_dumps_list_str(val_422);
  std::tuple<std::string> val_571 = std::make_tuple(val_569);
  return val_571;
}

inline std::tuple<>
loop_fn4(std::tuple<std::shared_ptr<std::vector<std::string>>> val_489,
         std::tuple<> val_490, std::string val_491) {
  std::shared_ptr<std::vector<std::string>> val_492 = std::get<0>(val_489);
  std::string val_493 = builtin::string::lower(val_491);

  int64_t val_495 = -1;
  std::shared_ptr<std::vector<std::string>> val_496 =
      builtin::string::split(val_493, val_494, val_495);
  std::shared_ptr<std::vector<std::string>> val_505 =
      std::make_shared<std::vector<std::string>>();
  std::tuple<std::shared_ptr<std::vector<std::string>>> val_520 =
      std::make_tuple(val_505);
  std::tuple<> val_521 = std::make_tuple();
  std::add_pointer<std::tuple<>(
      std::tuple<std::shared_ptr<std::vector<std::string>>>, std::tuple<>,
      std::string)>::type val_522 = &loop_fn5;

  std::tuple<> val_523 = val_521;
  for (auto &v2 : *val_496) {
    val_523 = val_522(val_520, val_523, v2);
  }

  std::add_pointer<bool(std::string, std::string)>::type val_528 = &bound_fn6;
  std::sort(val_505->begin(), val_505->end(),
            [&](auto left, auto right) { return bound_fn6(left, right); });

  bool val_531 = true;

  std::tuple<std::string> val_551 = std::make_tuple(val_550);
  std::tuple<std::string, bool> val_552 = std::make_tuple(val_530, val_531);
  std::add_pointer<std::tuple<std::string, bool>(
      std::tuple<std::string>, std::tuple<std::string, bool>,
      std::string)>::type val_553 = &loop_fn6;

  std::tuple<std::string, bool> val_554 = val_552;
  for (auto &v3 : *val_505) {
    val_554 = val_553(val_551, val_554, v3);
  }

  std::string val_555 = std::get<0>(val_554);
  bool val_556 = std::get<1>(val_554);
  val_492->push_back(val_555);
  std::tuple<> val_558 = std::make_tuple();
  return val_558;
}

inline std::tuple<>
loop_fn5(std::tuple<std::shared_ptr<std::vector<std::string>>> val_511,
         std::tuple<> val_512, std::string val_513) {
  std::shared_ptr<std::vector<std::string>> val_514 = std::get<0>(val_511);
  int64_t val_515 = val_513.size();
  int64_t val_516 = 2;
  bool val_517 = val_515 > val_516;

  if (val_517) {
    val_514->push_back(val_513);

  } else {
  }

  std::tuple<> val_519 = std::make_tuple();
  return val_519;
}

inline bool bound_fn6(std::string val_524, std::string val_525) {
  uint8_t val_526 = 0;
  bool val_527 = val_524 < val_525;
  return val_527;
}

inline std::tuple<std::string, bool>
loop_fn6(std::tuple<std::string> val_538, std::tuple<std::string, bool> val_539,
         std::string val_540) {
  std::string val_541 = std::get<0>(val_538);
  std::string val_542 = std::get<0>(val_539);
  bool val_543 = std::get<1>(val_539);
  bool val_544 = !val_543;

  std::string val_546;

  if (val_544) {
    std::string val_545 = val_542 + val_541;
    val_546 = val_545;
  } else {

    val_546 = val_542;
  }

  std::string val_547 = val_546 + val_540;
  bool val_548 = false;
  std::tuple<std::string, bool> val_549 = std::make_tuple(val_547, val_548);
  return val_549;
}

inline bool bound_fn7(std::string val_563, std::string val_564) {
  uint8_t val_565 = 0;
  bool val_566 = val_563 < val_564;
  return val_566;
}

inline std::tuple<std::string> except_fn1() {
  uint8_t val_570 = 0;

  std::tuple<std::string> val_573 = std::make_tuple(val_572);
  return val_573;
}
