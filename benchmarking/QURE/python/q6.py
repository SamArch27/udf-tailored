from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_comment):
    if not l_comment:
        return 'No comment provided' 
    sensitive_words = ['confidential', 'proprietary', 'secret']
    scrambled_comment = l_comment
    for word in sensitive_words:
        scrambled_comment = scrambled_comment.replace(word, '*' * len(word))
    words = scrambled_comment.split()
    scrambled_words = [''.join(sorted(word)) for word in words]
    scrambled_final = ' '.join(scrambled_words)
    return f"Masked and Scrambled: {scrambled_final}"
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