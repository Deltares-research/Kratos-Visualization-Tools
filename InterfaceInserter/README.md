# Interface creation

Create interface elements using an input MDPA mesh and a JSON wall configuration:

```text
python create_interfaces.py input.mdpa interface_config.json --output output.mdpa
```

The script uses the shared MDPA parser and mesh model in
`src/kratos_visualization_tools`, without needing the FEA-Tools repository or
the visualization dependencies. See the example configuration at the top of
`create_interfaces.py`.

The interface creator does not support nested SubModelParts. It writes nodes,
elements, conditions, tables, properties and their supported SubModelPart
memberships. Nonempty unsupported MDPA data blocks are rejected rather than
discarded.

Run the included tests from the project root with:

```text
python -m unittest discover -s InterfaceInserter
```
