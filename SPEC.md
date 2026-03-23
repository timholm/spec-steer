# spec-steer

**Language:** python
**Source:** https://arxiv.org/abs/2603.16219
**Estimated lines:** 250

## Problem

Personalized LLM generation either leaks private user data to the cloud or is limited by weak on-device models.

## Solution

An asymmetric edge-cloud framework implementing SpecSteer's Draft-Verify-Recover pipeline for privacy-preserving personalization. The edge model drafts using private context, the cloud validates reasoning via ratio-based verification without seeing raw data, and rejected tokens get local steering recovery. Achieves 2.36x speedup. Privacy-conscious enterprise AI platforms buy this.

## Expected Files

["spec_steer.py","test_spec_steer.py","README.md"]
