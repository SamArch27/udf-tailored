from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_shipmode, l_returnflag):
    
    shipmode_status = l_shipmode.upper()
    if l_returnflag == 'R':
        return_status = 'Returned'  
    else:
        return_status = 'Not Returned'
    

    in_air = 'AIR' in shipmode_status
    on_rail = 'RAIL' in shipmode_status

    if in_air:
        transport_mode = "Air Transport"
    else: 
        if on_rail:
            transport_mode = "Rail Transport"
        else:
            transport_mode = "Other Transport"
    
    result_summary = "Shipping Mode: " + transport_mode + ", Return Status: " + return_status
    
    return result_summary

# END UDF 0


# BEGIN QUERY
query = """
SELECT udf_0(l_shipmode, l_returnflag)FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_shipmode, l_returnflag)"))