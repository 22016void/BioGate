"""Segment primitives for contiguous window batches."""
import torch


def segment_ids(counts):
    return torch.arange(len(counts), device=counts.device).repeat_interleave(counts)


def segment_max(values, counts):
    return torch.segment_reduce(values, "max", lengths=counts)
