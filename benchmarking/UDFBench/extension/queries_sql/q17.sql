-- JGROUPORDERED (jcount = rows per term, then drop rows with a null) as a window count
WITH total_docid AS (
    SELECT COUNT(DISTINCT artifactid)  as doc_count FROM artifact_abstracts
)
select x.docid,x.term,(x.tf*(log_10(((SELECT max(doc_count) FROM total_docid)*1.0)/(1.0+x.jcount))+1.0)) as tfidf
from (select term, docid, tf, count(*) over (partition by term) as jcount from (
select  term,docid,(1.0*count(*))/(1.0* sum(count(*)) OVER (PARTITION BY docid)) AS tf
from(
        select docid, unnest(strsplitv(abstract).term) as term from(
            select  artifactid as docid, stem(filterstopwords(keywords(lowerize(abstract)))) as abstract from artifact_abstracts
        )
     )
    group by term,docid)
    where term is not null and docid is not null and tf is not null) as x
;
