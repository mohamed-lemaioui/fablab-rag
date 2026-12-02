# Synthetic network inventory

This file is fictional and uses RFC 5737 documentation addresses only.

## Management

| Device | Management IP | Role |
|---|---|---|
| demo-switch-01 | 192.0.2.10 | Access switch |
| demo-router-01 | 192.0.2.1 | Gateway |

## Example procedure

```sh
ping -c 1 192.0.2.10
```

The fictional access switch uses VLAN 100 for lab clients and VLAN 200 for voice.
