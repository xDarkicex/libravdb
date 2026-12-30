export class Filter {
    private type: string;
    private args: any;

    private constructor(type: string, args: any) {
        this.type = type;
        this.args = args;
    }

    public static eq(field: string, value: any): Filter {
        return new Filter("eq", { field, value });
    }

    public static neq(field: string, value: any): Filter {
        return Filter.not(Filter.eq(field, value));
    }

    public static gt(field: string, value: any): Filter {
        return new Filter("gt", { field, value });
    }

    public static gte(field: string, value: any): Filter {
        return Filter.or(Filter.gt(field, value), Filter.eq(field, value));
    }

    public static lt(field: string, value: any): Filter {
        return new Filter("lt", { field, value });
    }

    public static lte(field: string, value: any): Filter {
        return Filter.or(Filter.lt(field, value), Filter.eq(field, value));
    }

    public static in(field: string, value: any[]): Filter {
        return Filter.or(...value.map(v => Filter.eq(field, v)));
    }

    public static contains(field: string, value: string): Filter {
        return Filter.containsAny(field, [value]);
    }

    public static between(field: string, min: unknown, max: unknown): Filter {
        return new Filter("between", { field, value: [min, max] });
    }

    public static containsAny(field: string, values: readonly unknown[]): Filter {
        return new Filter("contains_any", { field, values });
    }

    public static containsAll(field: string, values: readonly unknown[]): Filter {
        return new Filter("contains_all", { field, values });
    }

    public static exactMatch(field: string, values: readonly unknown[]): Filter {
        return new Filter("exact_match", { field, values });
    }

    public static and(...filters: Filter[]): Filter {
        return new Filter("and", { filters: filters.map(f => f.toJSON()) });
    }

    public static or(...filters: Filter[]): Filter {
        return new Filter("or", { filters: filters.map(f => f.toJSON()) });
    }

    public static not(filter: Filter): Filter {
        return new Filter("not", { filter: filter.toJSON() });
    }

    public and(other: Filter): Filter {
        return Filter.and(this, other);
    }

    public or(other: Filter): Filter {
        return Filter.or(this, other);
    }

    public toJSON(): any {
        return {
            type: this.type,
            ...this.args
        };
    }
}
