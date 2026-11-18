
from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_shipmode):
    
    formatted_mode = l_shipmode.strip().upper()
    is_urgent = True;  
   
    if is_urgent:
        urgency_status = 'URGENT' 
    else:
        urgency_status = 'Non-urgent'

    in_air = 'AIR' in formatted_mode
    on_rail = 'RAIL' in formatted_mode
    
    if in_air:
        transport = 'Air transport ( ' + urgency_status + ')'
    else:
       if on_rail:
          transport = 'Rail transport ( ' + urgency_status + ')'
       else:
          transport = 'Other transport ( ' + urgency_status + ')'
    return transport
# END UDF 0


# BEGIN QUERY
query = """
SELECT udf_0(l_shipmode) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_shipmode)"))