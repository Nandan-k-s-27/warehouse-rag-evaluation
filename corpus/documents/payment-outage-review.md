---
source_id: payment-outage-review
title: Review of the Payment Outage of 18 July 2026
owner: Data Platform
allowed_roles: [staff]
valid_from: 2026-07-24
---

A review without blame of the evening when cards stopped working.

## What happened
Card payments failed in all stores for 74 minutes, from 18:12 to 19:26. UPI and cash kept working. An expired certificate on the payment gateway caused the failure.

## Impact
About 640 customers could not pay by card. Most of them used UPI. The queue at Andheri reached 40 minutes.

## What we changed
Certificates now renew by themselves 30 days before they expire, and an alert fires at 21 days if the renewal has not happened. Stores received a printed page that explains how to take payments during an outage.
