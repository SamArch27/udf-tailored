-- QFusor's Zillow queries (artifacts/queries.sql, Q11-Q14), as written (MonetDB's dialect,
-- which DuckDB also runs).

--
-- Q11 (zillow - small, medium, large)
--
SELECT sum(bathrooms) AS sum_ba, 
        sum(sqft) AS sum_sqft, 
        count(url) AS urls, 
        count(offer) AS offers, 
        count(zip_code) AS zip_codes
FROM 
    (
        SELECT t.bedrooms, 
                extract_ba(t.facts_and_features) AS bathrooms, 
                extract_sqft(t.facts_and_features) AS sqft,
                extract_pcode(t.postal_code) AS zip_code, 
                replace_o_a(strip(to_lower(url))) AS url, 
                extract_offer(title) AS offer
        FROM (
                SELECT extract_bd(facts_and_features) AS bedrooms, 
                        extract_price(price) AS price_n, * 
                FROM zillow
            ) AS t
        WHERE t.bedrooms < 10 AND t.price_n > 100000 AND t.price_n < 20000000
    ) AS t
GROUP BY t.bedrooms;

--
-- Q12 (7m & 14m rows)
--
select replace_o_a(strip(to_lower(url))) AS url from zillow; 


--
-- Q13 (tiny)
--
SELECT sum(extract_price(strip_dollar_sign(price)))
FROM
    (
        SELECT extract_bd(facts_and_features) AS bedrooms, price 
        FROM zillow
    ) AS T
WHERE T.bedrooms < 10
GROUP BY T.bedrooms;


-- 
-- Q14 (tiny)
-- 
SELECT sum(to_int(strip_commas(strip_dollar_sign(price)))),
        sum(add_one(sub_one(bedrooms))),
        sum(add_one(sub_one(extract_ba(facts_and_features)))),
        sum(add_one(sub_one(extract_sqft(facts_and_features)))),
        count(strip(replace_o_a(to_lower(city)))),
        count(to_lower(strip(fix_url(url)))),
        count(to_lower(replace_o_a((extract_pcode(postal_code))))),
        count(to_lower(replace_o_a(extract_offer(title))))
FROM
    (
        SELECT extract_bd(facts_and_features) AS bedrooms, *
        FROM zillow
    ) AS T
WHERE T.bedrooms < 10
GROUP BY T.bedrooms;
