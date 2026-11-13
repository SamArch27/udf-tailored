from pyspark.sql.functions import udf
from pyspark.sql.functions import count
from pyspark.sql.types import StringType

# BEGIN UDF 0
@udf(StringType())
def udf_0(l_shipinstruct):
  
    instruction_cleaned = l_shipinstruct.strip().lower()

    urgency_keywords = ['urgent', 'priority', 'express']
    standard_keywords = ['standard', 'normal', 'routine']
    
    urgent_count = sum(instruction_cleaned.count(word) for word in urgency_keywords)
    standard_count = sum(instruction_cleaned.count(word) for word in standard_keywords)

    if urgent_count > 0:
        urgency_level = "High Urgency"
    elif standard_count > 0:
        urgency_level = "Standard"
    else:
        urgency_level = "Unknown"
    
    words = instruction_cleaned.split(" ")
    word_count = len(words)
    if word_count > 10:
        complexity = "Complex Instruction"
    else:
        complexity = "Simple Instruction"

    instruction_summary = "Instruction: " + l_shipinstruct + " " + "Urgency Level: " + urgency_level+ " Word Count: " + str(word_count) + ", Complexity: " + complexity + " Urgent Keyword Count: " + str(urgent_count) +" , Standard Keyword Count: " + str(standard_count)

    is_fragile = 'fragile' in instruction_cleaned
    if is_fragile :
        instruction_summary = instruction_summary + " Warning: The instruction mentions [fragile] - Handle with care."
    
    no_bending = 'do not bend' in instruction_cleaned
    if no_bending:
        instruction_summary = instruction_summary + " Important: Instruction includes [Do not bend]."
    
    if urgent_count == 0 and standard_count == 0:
        instruction_summary = instruction_summary  + " No urgency keywords found in the instruction."
    
    return instruction_summary

# END UDF 0

# BEGIN QUERY
query = """
SELECT udf_0(l_shipinstruct) FROM lineitem
"""
# END QUERY

def compose_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query)

def compose_and_count_query(spark):
    spark.udf.register("udf_0", udf_0)
    return spark.sql(query).agg(count("udf_0(l_shipinstruct)"))
