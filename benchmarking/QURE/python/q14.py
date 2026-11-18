import pandas as pd
import numpy as np
import math  
from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType
from pyspark.sql.types import DoubleType



# BEGIN UDF 0

def udf_0(l_quantity, l_extendedprice):
    a = 1.0
    b = 1.0

    term1 = (l_quantity / a) ** 2.0 + (l_extendedprice / b) ** 2.0
    if term1 >= 1.0:
        root_term = sqrt(term1 - 1.0)
    else:
        root_term = 0.0

    eccentricity = sqrt(1.0 - (b / a) ** 2.0)
    if eccentricity == 0.0:
        eccentricity = 1e-6  

    distance = a * acos(min(1.0, root_term / eccentricity))

    angle = atan2(l_extendedprice, l_quantity)
    projection_x = a * cos(angle)
    projection_y = b * sin(angle)

    final_distance = sqrt((l_quantity - projection_x) ** 2.0 + (l_extendedprice - projection_y) ** 2.0)

    return round(final_distance, 4)

# END UDF 0

# BEGIN QUERY
query = """
SELECT udf_0(l_quantity, l_extendedprice)
FROM lineitem;
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_quantity, l_extendedprice)"))