
from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
def udf_0(l_comment):
    
    cleaned_comment = l_comment.lower().replace('!', '').replace('@', '')
    
    if 'special' in cleaned_comment  or 'urgent' in cleaned_comment:
        summary = "Keyword found in comment: " +cleaned_comment
    else:
        summary = "No special keywords in comment: "+cleaned_comment
    
    return summary

# END UDF 0


# BEGIN QUERY
query = """
SELECT udf_0(lineitem.l_comment) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_comment)"))