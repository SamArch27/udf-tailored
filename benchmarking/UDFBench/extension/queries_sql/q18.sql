-- aggregate_top (per arxivid the 5 largest similarities, rows with a null dropped) as row_number()
select * from (SELECT res.arxivid, res.pubmedid, res.similarity from (
  select * from (SELECT arxivid,
             pubmedid,
             JACCARD_udf(arxivterms,
                           pmcterms)
             AS similarity from (select * from (
       SELECT tt.column0 as arxivid,
                    JPACK(
                    FREQUENTTERMS(
                    STEM(
                    FILTERSTOPWORDS(
                    KEYWORDS(
                    tt.column1
                    ))), 10))
                    AS arxivterms
             FROM (select  unnest(file_q18('arxiv.csv', 'csv')) as tt  ) ),
              (SELECT t.id as pubmedid,
                   JPACK(
                   FREQUENTTERMS(
                   STEM(
                   FILTERSTOPWORDS(
                   KEYWORDS(
                   t.abstract
                   ))), 10))
                   AS pmcterms
             FROM (select  unnest(file_q18b('pubmed.txt', 'json')) as t) )))
  where arxivid is not null and similarity is not null
  qualify row_number() over (partition by arxivid order by similarity desc, pubmedid) <= 5
) as res where res.pubmedid is not null) ;
