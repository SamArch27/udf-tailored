from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_shipinstruct):
    
    cleaned_instruction = l_shipinstruct.strip().upper()

    is_urgent = 'URGENT' in cleaned_instruction
    is_standard = 'STANDARD' in cleaned_instruction
    
    if is_urgent:
        urgency = 'High Urgency'
    elif is_standard:
        urgency = 'Standard'
    else:
        urgency = 'Unknown Urgency'
    
    word_count = len(cleaned_instruction.split(" "))
    
    if word_count > 5:
        summary = "Complex instruction"
    else:
        summary = "Simple instruction"
    
    result_summary = "Cleaned Instruction: " + cleaned_instruction + ", Urgency: " + urgency + ", Words: " + str(word_count) +", Summary: " + summary
    
    return result_summary

# END UDF 0


# BEGIN QUERY
query = """
SELECT udf_0(lineitem.l_shipinstruct) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)


def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_shipinstruct)"))