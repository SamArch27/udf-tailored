from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_orderkey, l_partkey, l_shipmode):
    if not l_shipmode:
        return 'Missing ship mode'    
    
    if 'VIP' in l_shipmode.upper():
        mode_abbrev = l_shipmode[:3].upper() + '*'  
    else:
        mode_abbrev = ''
    
    id_part1 = str(l_orderkey).zfill(6)
    id_part2 = str(l_partkey).zfill(6)
    
    # Generate the unique ID
    unique_id = f"{id_part1}-{id_part2}-{mode_abbrev}"
    
    if len(l_shipmode) > 5:
        extra_code = l_shipmode[-2:].upper()
        unique_id += f"-{extra_code}"
    
    return unique_id
# END UDF 0


# BEGIN QUERY
query = """
SELECT udf_0(l_orderkey, l_partkey, l_shipmode) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_orderkey, l_partkey, l_shipmode)"))