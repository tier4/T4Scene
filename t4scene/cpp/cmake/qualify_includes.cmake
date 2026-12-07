# Rewrites the includes between generated schema files to their installed path.
# Run with -DDIR=<generated directory> -DSCHEMAS=<schema names>.
foreach(file IN LISTS SCHEMAS)
  foreach(ext cc h)
    set(path "${DIR}/${file}.pb.${ext}")
    file(READ "${path}" text)
    foreach(schema IN LISTS SCHEMAS)
      string(REPLACE "#include \"${schema}.pb.h\"" "#include \"t4_scene/protobuf/${schema}.pb.h\"" text "${text}")
    endforeach()
    file(WRITE "${path}" "${text}")
  endforeach()
endforeach()
