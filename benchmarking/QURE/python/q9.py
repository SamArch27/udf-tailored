from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
#Extract initials and analyze complexity of comment based on word count
@udf(StringType())
def udf_0(l_comment):
    l_comment = l_comment.strip()

    words = l_comment.split(" ")

    wordlist = (word[0].upper() for word in words if word != '')
    initials = ''.join(wordlist)
    word_count = len(words)
    
    if word_count > 20:
        complexity = "High complexity"
    elif word_count > 10:
        complexity = "Medium complexity"
    else:
        complexity = "Low complexity"
    
    return "Initials: " + initials + ", Word Count: " + str(word_count) +", Complexity: " + complexity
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