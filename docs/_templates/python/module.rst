{% if obj.display and is_own_page and not obj.is_top_level_object %}

:py:mod:`~{{ obj.id }}`
============{{ "=" * obj.id|length }}

.. py:module:: {{ obj.name }}

      {% if obj.docstring %}
.. autoapi-nested-parse::

   {{ obj.docstring|indent(3) }}
      {% endif %}
      {% set visible_children = obj.children -%}
      
      {% for type in ["class", "function", "exception"] %}
         {% set items = visible_children | selectattr("type", "equalto", type) | list %}

         {% if items %}
            {% set mod_items = [] %}
            {% set has_original = [] %}
            {%- for item in items -%}
               {% if obj.qual_name in item.obj["original_path"] %}
                  {% set _ = mod_items.append(item) %}
               {% endif %}
               {% if not item.obj["original_path"] %}
                  {% set _ = mod_items.append(item) %}
                  {% set _ = has_original.append(item) %}
               {% endif %}
            {%- endfor %}
            {% if mod_items %}

`{{ obj.short_name }}` {{ type | capitalize }}{% if type == 'class' %}e{% endif %}s
{{ "-" * obj.short_name|length }}------------
               {% if has_original %}
.. toctree::
   :hidden:

                  {% for item in has_original %}
   {{ item.include_path }}
                  {% endfor %}
               {% endif %}

.. autoapisummary::

               {% for item in mod_items %}
                  {% if item.obj["original_path"] %}
   {{ item.obj["original_path"] }}
                  {% else %}
   {{ item.obj["full_name"] }}
                  {% endif %}
               {% endfor %}
            {% endif %}
         {% endif %}
      {% endfor %}

      {% block subpackages %}
      {% set visible_subpackages = obj.subpackages | selectattr("display") | list %}
      {% set visible_submodules = obj.submodules | selectattr("display") | list %}
      {% if visible_subpackages or visible_submodules %}

`{{ obj.short_name }}` Module References
{{ "-" * obj.id|length }}------------

.. toctree::
   :hidden:

         {% for subpackage in visible_subpackages %}
   {{ subpackage.include_path }}
         {% endfor %}
         {% for submodule in visible_submodules %}
   {{ submodule.include_path }}
         {% endfor %}

.. autoapisummary::

         {% for subpackage in visible_subpackages %}
   {{ subpackage.id }}
         {% endfor %}
         {% for submodule in visible_submodules %}
   {{ submodule.id }}
         {% endfor %}

      {% endif %}
      {% endblock %}

      {% block data %}
      {% set possible_types = obj.children
         | selectattr("type", "equalto", "data")
         | selectattr("is_special_member", "equalto", False)
         | selectattr("imported", "equalto", False)
         | list %}

      {% if possible_types %}

`{{ obj.short_name }}` Contents
{{ "-" * obj.short_name|length }}------------

.. toctree::
   :hidden:

         {% for obj_item in possible_types %}
   {{ obj_item.include_path }}
         {% endfor %}

.. autoapisummary::

         {% for obj_item in possible_types %}
   {{ obj_item.id }}
         {% endfor %}

      {% endif %}
      {% endblock %}
      

{% endif %}