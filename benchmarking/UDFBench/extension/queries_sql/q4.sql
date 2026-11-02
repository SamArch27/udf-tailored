-- aggregate_avg / aggregate_median (pandas mean / median of the non-null values) as SQL
select (select avg(authors) from artifacts) as avg,
       (select median(authors) from artifacts) as median;
