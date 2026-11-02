-- aggregate_count (pandas count of the non-null values) as SQL count
select (select count(pairs) from (Select unnest(combinations(clean(authorlist), 2)) as pairs from artifact_authorlists
        where jsoncount(authorlist)<=50)) as aggregate_count;
