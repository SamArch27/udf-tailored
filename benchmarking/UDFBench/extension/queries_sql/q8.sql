-- aggregate_avg as SQL avg (the subqueries are UDFBench's, unchanged)
select (select avg(target) from (Select jsoncount(target) as target
from artifact_citations,artifact_authorlists where artifact_citations.artifactid=artifact_authorlists.artifactid)) as avg_cit,
       (select avg(authorlist) from (Select jsoncount(authorlist) as authorlist
from artifact_citations,artifact_authorlists where artifact_citations.artifactid=artifact_authorlists.artifactid)) as avg_auth;
