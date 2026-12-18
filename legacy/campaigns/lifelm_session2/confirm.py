"""Use the verified comparison path on the new independent confirmation stream."""

from lifelm_campaign_v2 import evaluation
from lifelm_campaign_v2.confirm import main
from .curriculum import install

select_paired = evaluation.generation_cases


def select_confirmation_pairs(rows, limit):
    # The full 12 long rows cover beginning, middle, end and both task families.
    long = [row for row in rows if len(row.prompt)>2048]
    if long and limit>=len(long)+4:
        short = [row for row in rows if len(row.prompt)<=2048]
        return long+select_paired(short,limit-len(long))
    return select_paired(rows,limit)


if __name__=="__main__":
    install()
    evaluation.generation_cases=select_confirmation_pairs
    main()
