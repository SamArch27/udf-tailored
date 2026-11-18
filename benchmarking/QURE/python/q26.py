from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_shipinstruct, l_comment):  
    cleaned_instruction = l_shipinstruct.lower().strip()
    cleaned_comment = l_comment.upper().strip()
    
    instruction_length = len(cleaned_instruction)
    comment_length = len(cleaned_comment)
    
    if instruction_length > 20:
        instruction_summary = f"Instruction: {cleaned_instruction[:20]}... (truncated)"
    else:
        instruction_summary = f"Instruction: {cleaned_instruction}"
    
    if comment_length > 30:
        comment_summary = f"Comment: {cleaned_comment[:30]}... (truncated)"
    else:
        comment_summary = f"Comment: {cleaned_comment}"
    
    result = f"{instruction_summary}\n{comment_summary}"
    
    return result
# END UDF 0

# BEGIN QUERY
query = """
SELECT udf_0(lineitem.l_shipinstruct, lineitem.l_comment) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)

def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_shipinstruct, l_comment)"))