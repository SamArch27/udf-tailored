#pragma once
std::string val_149 = std::string(" ",1);
std::string val_179 = std::string("",0);
std::string val_199 = std::string(" ",1);
std::string val_295 = std::string(" ",1);
std::string val_304 = std::string("",0);
std::string val_324 = std::string(" ",1);
std::string val_346 = std::string("[]",2);



    inline std::string clean(std::string val_0);
    
    inline std::tuple<std::string> try_fn1(std::string val_4);
    
    inline std::tuple<> loop_fn0(std::tuple<std::shared_ptr<std::vector<std::string>>> val_13, std::tuple<> val_14, std::string val_15);
    
    inline std::tuple<> loop_fn5(std::tuple<std::shared_ptr<std::vector<std::string>>> val_144, std::tuple<> val_145, std::string val_146);
    
    inline std::tuple<> loop_fn6(std::tuple<std::shared_ptr<std::vector<std::string>>> val_166, std::tuple<> val_167, std::string val_168);
    
    inline std::tuple<std::string, bool> loop_fn7(std::tuple<std::string> val_187, std::tuple<std::string, bool> val_188, std::string val_189);
    
    inline std::tuple<> loop_fn10(std::tuple<std::shared_ptr<std::vector<std::string>>> val_290, std::tuple<> val_291, std::string val_292);
    
    inline bool bound_fn2(std::string val_298, std::string val_299);
    
    inline std::tuple<std::string, bool> loop_fn11(std::tuple<std::string> val_312, std::tuple<std::string, bool> val_313, std::string val_314);
    
    inline bool bound_fn3(std::string val_337, std::string val_338);
    
    inline std::tuple<std::string> except_fn1();
    
    inline std::string clean(std::string val_0){
        uint8_t val_1 = 0;
    uint8_t val_2 = 0;
    uint8_t val_3 = 0;
    builtin::bound_fn<std::add_pointer<std::tuple<std::string>(std::string)>::type, std::string> val_348 = builtin::bound_fn(&try_fn1, val_0);
    std::add_pointer<std::tuple<std::string>()>::type val_349 = &except_fn1;

        std::tuple<std::string> val_350;
        try{
            val_350 = try_fn1(val_0);
            } catch (...) {
            val_350 = except_fn1();
            }
    
    std::string val_351 = std::get<0>(val_350);
    return val_351;
    }
    
    inline std::tuple<std::string> try_fn1(std::string val_4){
        uint8_t val_5 = 0;
    std::shared_ptr<std::vector<std::string>> val_6 =  builtin::json_loads_list_str(val_4);
    std::shared_ptr<std::vector<std::string>> val_9 = std::make_shared<std::vector<std::string>>();
    std::tuple<std::shared_ptr<std::vector<std::string>>> val_20 = std::make_tuple(val_9);
    std::tuple<> val_21 = std::make_tuple();
    std::add_pointer<std::tuple<>(std::tuple<std::shared_ptr<std::vector<std::string>>>, std::tuple<>, std::string)>::type val_22 = &loop_fn0;

        std::tuple<> val_23 = val_21;
        for (auto& v1: *val_6){
            val_23 = val_22(val_20,val_23, v1);
        }
                
    std::shared_ptr<std::vector<std::string>> val_83 = std::make_shared<std::vector<std::string>>();
    std::tuple<std::shared_ptr<std::vector<std::string>>> val_208 = std::make_tuple(val_83);
    std::tuple<> val_209 = std::make_tuple();
    std::add_pointer<std::tuple<>(std::tuple<std::shared_ptr<std::vector<std::string>>>, std::tuple<>, std::string)>::type val_210 = &loop_fn5;

        std::tuple<> val_211 = val_209;
        for (auto& v2: *val_9){
            val_211 = val_210(val_208,val_211, v2);
        }
                
    std::shared_ptr<std::vector<std::string>> val_250 = std::make_shared<std::vector<std::string>>();
    std::tuple<std::shared_ptr<std::vector<std::string>>> val_333 = std::make_tuple(val_250);
    std::tuple<> val_334 = std::make_tuple();
    std::add_pointer<std::tuple<>(std::tuple<std::shared_ptr<std::vector<std::string>>>, std::tuple<>, std::string)>::type val_335 = &loop_fn10;

        std::tuple<> val_336 = val_334;
        for (auto& v3: *val_83){
            val_336 = val_335(val_333,val_336, v3);
        }
                
    std::add_pointer<bool(std::string, std::string)>::type val_341 = &bound_fn3;
    std::sort(val_250->begin(), val_250->end(),[&](auto left, auto right){return bound_fn3(left,right);});
    std::string val_343 =  builtin::json_dumps_list_str(val_250);
    std::tuple<std::string> val_345 = std::make_tuple(val_343);
    return val_345;
    }
    
    inline std::tuple<> loop_fn0(std::tuple<std::shared_ptr<std::vector<std::string>>> val_13, std::tuple<> val_14, std::string val_15){
        std::shared_ptr<std::vector<std::string>> val_16 = std::get<0>(val_13);
    std::string val_17 =  builtin::string::lower(val_15);
    val_16->push_back(val_17);
    std::tuple<> val_19 = std::make_tuple();
    return val_19;
    }
    
    inline std::tuple<> loop_fn5(std::tuple<std::shared_ptr<std::vector<std::string>>> val_144, std::tuple<> val_145, std::string val_146){
        std::shared_ptr<std::vector<std::string>> val_147 = std::get<0>(val_144);
    uint8_t val_148 = 0;

    int64_t val_150 = -1;
    std::shared_ptr<std::vector<std::string>> val_151 =  builtin::string::split(val_146,val_149,val_150);
    std::shared_ptr<std::vector<std::string>> val_160 = std::make_shared<std::vector<std::string>>();
    std::tuple<std::shared_ptr<std::vector<std::string>>> val_175 = std::make_tuple(val_160);
    std::tuple<> val_176 = std::make_tuple();
    std::add_pointer<std::tuple<>(std::tuple<std::shared_ptr<std::vector<std::string>>>, std::tuple<>, std::string)>::type val_177 = &loop_fn6;

        std::tuple<> val_178 = val_176;
        for (auto& v4: *val_151){
            val_178 = val_177(val_175,val_178, v4);
        }
                

    bool val_180 = true;

    std::tuple<std::string> val_200 = std::make_tuple(val_199);
    std::tuple<std::string, bool> val_201 = std::make_tuple(val_179, val_180);
    std::add_pointer<std::tuple<std::string, bool>(std::tuple<std::string>, std::tuple<std::string, bool>, std::string)>::type val_202 = &loop_fn7;

        std::tuple<std::string, bool> val_203 = val_201;
        for (auto& v5: *val_160){
            val_203 = val_202(val_200,val_203, v5);
        }
                
    std::string val_204 = std::get<0>(val_203);
    bool val_205 = std::get<1>(val_203);
    val_147->push_back(val_204);
    std::tuple<> val_207 = std::make_tuple();
    return val_207;
    }
    
    inline std::tuple<> loop_fn6(std::tuple<std::shared_ptr<std::vector<std::string>>> val_166, std::tuple<> val_167, std::string val_168){
        std::shared_ptr<std::vector<std::string>> val_169 = std::get<0>(val_166);
    int64_t val_170 = val_168.size();
    int64_t val_171 = 2;
    bool val_172 = val_170>val_171;

    
    
        if (val_172){
        val_169->push_back(val_168);
    
        } else {
    
    
        }
    
    std::tuple<> val_174 = std::make_tuple();
    return val_174;
    }
    
    inline std::tuple<std::string, bool> loop_fn7(std::tuple<std::string> val_187, std::tuple<std::string, bool> val_188, std::string val_189){
        std::string val_190 = std::get<0>(val_187);
    std::string val_191 = std::get<0>(val_188);
    bool val_192 = std::get<1>(val_188);
    bool val_193 = !val_192;

        std::string val_195;
    
        if (val_193){
        std::string val_194 = val_191+val_190;
        val_195 = val_194;
        } else {
    
        val_195 = val_191;
        }
    
    std::string val_196 = val_195+val_189;
    bool val_197 = false;
    std::tuple<std::string, bool> val_198 = std::make_tuple(val_196, val_197);
    return val_198;
    }
    
    inline std::tuple<> loop_fn10(std::tuple<std::shared_ptr<std::vector<std::string>>> val_290, std::tuple<> val_291, std::string val_292){
        std::shared_ptr<std::vector<std::string>> val_293 = std::get<0>(val_290);
    uint8_t val_294 = 0;

    int64_t val_296 = -1;
    std::shared_ptr<std::vector<std::string>> val_297 =  builtin::string::split(val_292,val_295,val_296);
    std::add_pointer<bool(std::string, std::string)>::type val_302 = &bound_fn2;
    std::sort(val_297->begin(), val_297->end(),[&](auto left, auto right){return bound_fn2(left,right);});

    bool val_305 = true;

    std::tuple<std::string> val_325 = std::make_tuple(val_324);
    std::tuple<std::string, bool> val_326 = std::make_tuple(val_304, val_305);
    std::add_pointer<std::tuple<std::string, bool>(std::tuple<std::string>, std::tuple<std::string, bool>, std::string)>::type val_327 = &loop_fn11;

        std::tuple<std::string, bool> val_328 = val_326;
        for (auto& v6: *val_297){
            val_328 = val_327(val_325,val_328, v6);
        }
                
    std::string val_329 = std::get<0>(val_328);
    bool val_330 = std::get<1>(val_328);
    val_293->push_back(val_329);
    std::tuple<> val_332 = std::make_tuple();
    return val_332;
    }
    
    inline bool bound_fn2(std::string val_298, std::string val_299){
        uint8_t val_300 = 0;
    bool val_301 = val_298<val_299;
    return val_301;
    }
    
    inline std::tuple<std::string, bool> loop_fn11(std::tuple<std::string> val_312, std::tuple<std::string, bool> val_313, std::string val_314){
        std::string val_315 = std::get<0>(val_312);
    std::string val_316 = std::get<0>(val_313);
    bool val_317 = std::get<1>(val_313);
    bool val_318 = !val_317;

        std::string val_320;
    
        if (val_318){
        std::string val_319 = val_316+val_315;
        val_320 = val_319;
        } else {
    
        val_320 = val_316;
        }
    
    std::string val_321 = val_320+val_314;
    bool val_322 = false;
    std::tuple<std::string, bool> val_323 = std::make_tuple(val_321, val_322);
    return val_323;
    }
    
    inline bool bound_fn3(std::string val_337, std::string val_338){
        uint8_t val_339 = 0;
    bool val_340 = val_337<val_338;
    return val_340;
    }
    
    inline std::tuple<std::string> except_fn1(){
        uint8_t val_344 = 0;

    std::tuple<std::string> val_347 = std::make_tuple(val_346);
    return val_347;
    }
    