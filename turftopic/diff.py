from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass
from typing import Literal

import numpy as np
from rich.console import Console
from rich.table import Table
from scipy.stats import rankdata
from sklearn.metrics.pairwise import cosine_similarity

from turftopic.feature_importance import fighting_words

# Node labels
NodeType = Literal["merge", "update", "new", "unchanged"]


@dataclass
class Node:
    i: int
    type: NodeType
    from_left: list[int]
    from_right: list[int]


@dataclass
class TopicDiff:
    left_components: np.ndarray
    right_components: np.ndarray
    merged_components: np.ndarray
    vocab: np.ndarray
    left_names: np.ndarray
    right_names: np.ndarray
    merged_names: np.ndarray
    merge_history: np.ndarray
    vocab_embeddings: np.ndarray | None = None
    left_vectors: np.ndarray | None = None
    merged_vectors: np.ndarray | None = None
    right_vectors: np.ndarray | None = None

    @classmethod
    def from_merge(
        cls,
        left,
        right,
        match_threshold=0.7,
        merge_method="asymmetric_mean",
        weighted=True,
    ):
        merged = deepcopy(left).merge_with(
            right,
            match_threshold=match_threshold,
            merge_method=merge_method,
            weighted=weighted,
        )
        left = deepcopy(left)
        left.update_vocabulary(merged)
        merge_history = merged.merge_history_
        res = cls(
            left_components=left.components_,
            right_components=merged.vectorizer.pad_right(right.components_),
            merged_components=merged.components_,
            vocab=merged.get_vocab(),
            left_names=left.topic_names,
            right_names=right.topic_names,
            merged_names=merged.topic_names,
            merge_history=merge_history,
            vocab_embeddings=getattr(merged, "vocab_embeddings", None),
            left_vectors=getattr(left, "topic_vectors_", None),
            right_vectors=getattr(right, "topic_vectors_", None),
            merged_vectors=getattr(merged, "topic_vectors_", None),
        )
        return (merged, res)

    def get_nodes(self, node_type: NodeType | None = None):
        left_to, right_to = self.merge_history
        from_left = defaultdict(list)
        from_right = defaultdict(list)
        left_to, right_to = self.merge_history
        for i_left, i_merged in enumerate(left_to):
            from_left[i_merged].append(i_left)
        for i_right, i_merged in enumerate(right_to):
            from_right[i_merged].append(i_right)
        n_nodes = self.merged_components.shape[0]
        from_right = [from_right[i] for i in range(n_nodes)]
        from_left = [from_left[i] for i in range(n_nodes)]
        nodes = []
        for i_node, (_from_left, _from_right) in enumerate(
            zip(from_left, from_right)
        ):
            if len(_from_left) == 0:
                nodes.append(Node(i_node, "new", _from_left, _from_right))
            elif (len(_from_left) == 1) and (len(_from_right) != 0):
                nodes.append(Node(i_node, "update", _from_left, _from_right))
            elif (len(_from_left) == 1) and (len(_from_right) == 0):
                nodes.append(
                    Node(i_node, "unchanged", _from_left, _from_right)
                )
            else:
                nodes.append(Node(i_node, "merge", _from_left, _from_right))
        if node_type is not None:
            nodes = [node for node in nodes if node.type == node_type]
        return nodes

    def incoming_outgoing(self, k: int = 5):
        res = defaultdict(dict)
        updated_nodes = self.get_nodes("update")
        for node in updated_nodes:
            i_left = node.from_left[0]
            left_comp = self.left_components[i_left]
            merged_comp = self.merged_components[node.i]
            left_top = np.argsort(-np.abs(left_comp))[:k]
            merged_top = np.argsort(-np.abs(merged_comp))[:k]
            outgoing = list(set(left_top) - set(merged_top))
            incoming = list(set(merged_top) - set(left_top))
            res[node.i]["outgoing"] = self.vocab[outgoing].tolist()
            res[node.i]["incoming"] = self.vocab[incoming].tolist()
        return res

    def rankdiff(self, k: int = 5):
        updated_nodes = self.get_nodes("update")
        res = dict()
        for node in updated_nodes:
            i_left = node.from_left[0]
            left_rank = rankdata(self.left_components[i_left])
            merged_rank = rankdata(self.merged_components[node.i])
            rank_diff = (merged_rank - left_rank).astype(int)
            top_diff = np.argsort(-np.abs(rank_diff))[:k]
            res[node.i] = list(
                zip(
                    self.vocab[top_diff].tolist(), rank_diff[top_diff].tolist()
                )
            )
        return res

    def difference_vector(self, k: int = 5):
        if (
            (self.left_vectors is None)
            or (self.merged_vectors is None)
            or (self.vocab_embeddings is None)
        ):
            raise ValueError(
                "You can only use difference_vector when both models have topic_vectors_ and vocab_embeddings"
            )
        updated_nodes = self.get_nodes("update")
        res = defaultdict(list)
        for node in updated_nodes:
            left_i = node.from_left[0]
            diff_vector = (
                self.merged_vectors[node.i] - self.left_vectors[left_i]
            )
            score = np.ravel(
                cosine_similarity([diff_vector], self.vocab_embeddings)
            )
            top = np.argsort(-score)[:k]
            top = top[score[top] > 0].tolist()
            if not len(top):
                continue
            res[node.i] = self.vocab[top].tolist()
        return res

    def fighting_words_diff(self, k: int = 5):
        if np.any(self.left_components < 0) or np.any(
            self.merged_components < 0
        ):
            raise ValueError(
                "You can only use fighting words when both models only have positive components"
            )
        res = dict()
        updated_nodes = self.get_nodes("update")
        for node in updated_nodes:
            left_i = node.from_left[0]
            left_comp = self.left_components[left_i]
            merged_comp = self.merged_components[node.i]
            # One-hot representation
            left_to_merged, merged_to_left = fighting_words(
                np.eye(2), np.stack([left_comp, merged_comp])
            )
            score = merged_to_left
            top = np.argsort(-score)[:k]
            top = top[score[top] > 0].tolist()
            if not len(top):
                continue
            res[node.i] = self.vocab[top].tolist()
        return res

    def describe_updates(self, k: int = 5):
        left_to, right_to = self.merge_history
        _incoming_outgoing = self.incoming_outgoing(k)
        _rankdiff = self.rankdiff(k)
        try:
            _diffvec = self.difference_vector(k)
        except ValueError:
            _diffvec = dict()
        try:
            _fw = self.fighting_words_diff(k)
        except ValueError:
            _fw = dict()
        entries = defaultdict(dict)
        updated_nodes = self.get_nodes("update")
        for node in updated_nodes:
            i_o = _incoming_outgoing.get(node.i, dict())
            topics_to_merge = (
                np.array(self.left_names)[node.from_left].tolist()
                + np.array(self.right_names)[node.from_right].tolist()
            )
            merged_name = self.merged_names[node.i]
            entry = {
                "New Name": merged_name,
                "Merge": "\n + ".join(topics_to_merge),
                "Fighting Words": _fw.get(node.i, list()),
                "Incoming": i_o["incoming"],
                "Outgoing": i_o["incoming"],
                "Rank Difference": _rankdiff.get(node.i, list()),
                "Difference Vector": _diffvec.get(node.i, list()),
            }
            entries[node.i] = entry
        return entries

    def describe_new(self, k: int = 5):
        left_to, right_to = self.merge_history
        new_nodes = self.get_nodes("new")
        res = defaultdict(dict)
        for node in new_nodes:
            comp = self.merged_components[node.i]
            top = np.argsort(-comp)[:k]
            top = top[comp[top] != 0]
            entry = {
                "Name": self.merged_names[node.i],
                "Keywords": self.vocab[top].tolist(),
            }
            res[node.i] = entry
        return res

    def describe_merges(self, k: int = 5):
        left_to, right_to = self.merge_history
        merge_nodes = self.get_nodes("merge")
        res = defaultdict(dict)
        for node in merge_nodes:
            comp = self.merged_components[node.i]
            top = np.argsort(-comp)[:k]
            top = top[comp[top] != 0]
            merge_str = ""
            for i_left in node.from_left:
                merge_str += self.left_names[i_left]
                if i_left != (len(node.from_left) - 1):
                    merge_str += "\n + "
            merge_str += "\n     +     \n"
            for i_right in node.from_right:
                merge_str += self.right_names[i_right]
                if i_right != (len(node.from_right) - 1):
                    merge_str += "\n + "
            entry = {
                "Name": self.merged_names[node.i],
                "Merged From": merge_str,
                "Keywords": self.vocab[top].tolist(),
            }
            res[node.i] = entry
        return res

    def _desc_table(
        self, desc: dict[int, dict], title="", color="", bgcolor=""
    ):
        table = Table(show_lines=True, title=title)
        if len(desc) == 0:
            return table
        columns = list(desc.values())[0].keys()
        for column in columns:
            style = color
            if bgcolor:
                style += f"on {bgcolor}"
            table.add_column(
                column, justify="left", style=style, max_width=100
            )
        for i_comp, update in desc.items():
            row = []
            for column in columns:
                val = update.get(column, list())
                if isinstance(val, list):
                    val = ", ".join([str(e) for e in val])
                row.append(str(val))
            table.add_row(*row)
        return table

    def print_diff(self, k: int = 3):
        updates_table = self._desc_table(
            self.describe_updates(k), title="Updated", color="purple"
        )
        new_table = self._desc_table(
            self.describe_new(k), title="New", color="green"
        )
        merge_table = self._desc_table(
            self.describe_merges(k), title="Merged", color="blue"
        )
        console = Console()
        console.print(new_table)
        console.print(merge_table)
        console.print(updates_table)
