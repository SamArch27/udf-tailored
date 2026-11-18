from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_extendedprice, l_discount, l_quantity):
    if l_discount < 0.0 or l_discount > 1.0 or l_extendedprice < 0.0:
        result = 'Invalid price or discount'
        return result 
    
    final_price = l_extendedprice * (1.0 - l_discount)
    if l_quantity > 50.0:
        bulk_status = 'Bulk Order'
    else: 
        bulk_status ='Regular Order'
    
    if l_discount < 0.1:
        discount_category = 'Low Discount'
    else: 
        discount_category = 'High Discount'
    
    result1 = 'Final Price: ' + str(final_price) + ', ' +  'Quantity: ' + str(l_quantity) + ', ' + 'Order Type: ' + bulk_status + ', ' +  'Discount Category: ' + discount_category  

    return result1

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