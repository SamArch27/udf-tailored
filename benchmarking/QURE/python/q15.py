from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_comment):
    
    sensitive_words = ['damaged', 'late', 'urgent', 'confidential']
    positive_keywords = ['excellent', 'good', 'satisfied']
    negative_keywords = ['bad', 'delayed', 'broken', 'terrible']
    
    comment_cleaned = l_comment.strip().lower()
    
    positive_count = 0
    negative_count = 0

    for word in sensitive_words:
        comment_cleaned = comment_cleaned.replace(word, '******')

    for word_pos in positive_keywords:
        positive_count += comment_cleaned.count(word_pos)
    
    for word_neg in negative_keywords:
        negative_count += comment_cleaned.count(word_neg)

    if positive_count > negative_count:
        sentiment = "Positive"
    elif negative_count > positive_count:
        sentiment = "Negative"
    else:
        sentiment = "Neutral"

    redacted_comment = ''

    l_comment_split = l_comment.split(" ")
    for word_redacted in l_comment_split:
        word_redacted_lower = word_redacted.lower()
        is_sensitive = word_redacted.lower() in sensitive_words
        if is_sensitive:
            redacted_comment = redacted_comment + '****** '
        else:
            redacted_comment = redacted_comment + word 
            redacted_comment = redacted_comment + ' '

    summary = "Original Comment: " + l_comment + " " + "Redacted Comment: " + redacted_comment.strip() + " " + "Sentiment: " + sentiment + " " + "Positive Words: " + str(positive_count) + ", Negative Words: " + str(negative_count)
    

    is_damaged =  'damaged' in l_comment.lower()
    is_late = 'late' in l_comment.lower()

    if is_damaged:
        summary = summary + " Warning: The comment mentions a damaged item."
    if is_late:
        summary = summary + " Warning: The comment mentions late delivery."

    is_confidential = 'confidential' in l_comment.lower()

    if is_confidential:
        summary = summary + "Confidential content detected: Handle with care."

    return summary
# END UDF 0

# BEGIN QUERY
query = """
SELECT udf_0(l_comment) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_comment)"))
