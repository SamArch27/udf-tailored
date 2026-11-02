-- kmeans_recursive: the SQL string it runs is here, grouped by type with each group's points as a list (a point
-- with a NULL fundedamount is dropped, as dropna does); per group, kmeans_recursive_labels clusters the values
-- (k = 5) -- scikit-learn's KMeans in CPython, builtin::kmeans1d_labels compiled
-- (each list in id order: the same input, so the same clusters, however many threads build it)
with d as (
    select id, type, sum(fundedamount) as fundedamount from (
            select artifacts.id as id, artifacts.type as type, converttoeuro(projects.fundedamount, projects.currency) as fundedamount
            from  artifacts, projects, projects_artifacts
            where artifacts.id = projects_artifacts.artifactid and projects_artifacts.projectid = projects.id and projects.fundedamount>0.0) group by id, type
), g as (
    select type, list(struct_pack(id := id, v := fundedamount) ORDER BY id) as pts
    from d where fundedamount is not null and type is not null group by type
)
select cluster_id, p.v as fundedamount, p.id as id, type from (
    select type, unnest(pts) as p, unnest(kmeans_recursive_labels(list_transform(pts, lambda x: x.v), 5)) as cluster_id from g
);
