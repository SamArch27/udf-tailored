-- aggregate_avg as SQL avg (the subqueries are UDFBench's, unchanged)
select (select avg(citations) from (select jsoncount(t.citations) as citations from(
    select unnest(file_q7('pubmed_q7.txt','json')) as t))) as avg_cit,
       (select avg(authors) from (select jsoncount(t.authors) as authors from(
    select unnest(file_q7('pubmed_q7.txt','json')) as t))) as avg_auth;
