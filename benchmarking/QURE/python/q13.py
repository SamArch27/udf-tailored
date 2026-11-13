from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType


# BEGIN UDF 0
@udf(StringType())
def udf_0(l_comment):
    
    comment_length = len(l_comment)
    word_count = len(l_comment.split(" "))
    
    cleaned_comment_temp = l_comment.lower().replace('urgent', '')
    cleaned_comment = cleaned_comment_temp.replace('important', '').strip()
    vowel_count = sum(1 for char in cleaned_comment if char in ['a','e','i','o','u'])

    is_damaged = 'damaged' in cleaned_comment
    is_late = 'late' in cleaned_comment

    if is_damaged:
        status = 'Item Damaged'
    elif is_late:
        status = 'Late Delivery'
    else:
        status = 'No Issues'
    
    analysis_summary = "Original Comment: " + l_comment + " " + "Cleaned Comment: " + cleaned_comment + " " + "Length: " + str(comment_length) + ", Words: " + str(word_count) +", Vowels: " + str(vowel_count) + " " + "Status: " + status
        
    return analysis_summary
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