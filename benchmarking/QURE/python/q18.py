import pandas as pd
import numpy as np
import math  
from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType
from pyspark.sql.types import DoubleType



# BEGIN UDF 0

def udf_0(o_totalprice):
    period = 0.01
    term_1 = (1.0 / 1.0) * math.sin(2.0 * math.pi * 1.0 * o_totalprice / period)
    term_2 = (1.0 / 2.0) * math.sin(2.0 * math.pi * 2.0 * o_totalprice / period)
    term_3 = (1.0 / 3.0) * math.sin(2.0 * math.pi * 3.0 * o_totalprice / period)
    term_4 = (1.0 / 4.0) * math.sin(2.0 * math.pi * 4.0 * o_totalprice / period)
    term_5 = (1.0 / 5.0) * math.sin(2.0 * math.pi * 5.0 * o_totalprice / period)

    result = term_1 + term_2 + term_3 + term_4 + term_5

    price_adjustment = math.cos(o_totalprice / period) * 0.05
    result += price_adjustment

    normalization_factor = 1.0 + abs(o_totalprice) * 0.01
    final_result = result / normalization_factor

    return round(final_result, 4)


# END UDF 0

# BEGIN QUERY
query = """
SELECT udf_0(o_totalprice)
FROM  
    orders 

"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(o_totalprice)"))