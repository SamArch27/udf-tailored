from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_extendedprice, l_discount, l_quantity):
    
    final_price = l_extendedprice * (1.0 - l_discount)
    if l_quantity > 50.0:
        final_price = final_price * 0.9  # Bulk discount

    if l_discount < 0.1:
        discount_category = 'Low' 
    else: 
        discount_category = 'High'
    
    result_summary = "Original Price: + " + str(l_extendedprice) +  "Discount: " + str(l_discount) + " (" + discount_category + "), " + "Quantity: " + str(l_quantity) + ", " + "Final Price: " + str(final_price)
   
    return result_summary
# END UDF 0


# BEGIN QUERY
query = """
SELECT udf_0(l_extendedprice, l_discount, l_quantity) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_extendedprice, l_discount, l_quantity)"))